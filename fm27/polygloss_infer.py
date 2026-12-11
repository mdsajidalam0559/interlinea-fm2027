"""Run a PolyGloss (ByT5) checkpoint on dev/test, parse interleaved output into gloss + segmentation.

Works locally (bf16 on Ampere) and on Kaggle T4 (use --dtype fp32; T4 has no bf16, fp16 overflows in T5).

  python fm27/polygloss_infer.py --split dev --out preds/polygloss_zs_dev.jsonl
  python fm27/polygloss_infer.py --model path/to/finetuned --split test --out preds/pg_ft_test.jsonl --beams 4 --nbest 4
"""

import argparse
import json
import pathlib
import re
import sys
import time

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "lecslab/polygloss-byt5-interleaved-2025-12-28"


def make_prompt(transcription, translation, language, metalanguage="English", task="t2sg"):
    """Exactly the PolyGloss *training* templates (src/dataset/polygloss.*.prompt in lecs-lab/polygloss).
    NB: the HF `predict_igt` helper adds indentation the model never saw in training -- do not use it."""
    transcription = " ".join(transcription.split())
    translation = " ".join(translation.split()) if translation and translation.strip() else "None"
    metalanguage = metalanguage if translation != "None" else "English"
    language = language or "an unknown language"
    if task == "t2sg":
        return (f"Predict the glosses and morphological segmentation (in parentheses) for the following text in {language}.\n\n"
                f"Text in {language}: {transcription}\nTranslation in {metalanguage}: {translation}\n\nOutput:")
    if task == "t2g":
        return (f"Predict the glosses for the following text in {language}.\n\n"
                f"Text in {language}: {transcription}\nTranslation in {metalanguage}: {translation}\n\nGlosses: ")
    raise ValueError(task)


# PolyGloss uses Glottolog names, which ST2027 already uses. Mukri was unseen; Central Kurdish is its closest seen relative.
PG_LANG_NAME = {"ckb": "Central Kurdish"}


def _split_outside_parens(word):
    """Split on - / = only at paren depth 0; returns (pieces, dividers)."""
    pieces, divs, cur, depth = [], [], "", 0
    for ch in word:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch in "-=" and depth == 0:
            pieces.append(cur)
            divs.append(ch)
            cur = ""
        else:
            cur += ch
    pieces.append(cur)
    return pieces, divs


_SEG_AT_END = re.compile(r"^(.*)\(([^()]*)\)$")


def parse_interleaved(out: str):
    """'COM(x)-buscar(tok) sea(sey)' -> ('COM-buscar sea', 'x-tok sey').
    Like upstream split_interleaved_segments: the *last* parenthesised group of a morpheme is the segment,
    so glosses that contain parentheses themselves (Ainu '4.(A)', Lezgi 'captivity(rus)') survive."""
    gl_words, seg_words = [], []
    for word in out.split():
        pieces, divs = _split_outside_parens(word)
        gs, ss = [], []
        for piece in pieces:
            m = _SEG_AT_END.match(piece)
            if m:
                gs.append(m.group(1))
                ss.append(m.group(2))
            else:
                gs.append(piece)
                ss.append(piece)
        divs = divs + [""]
        gl_words.append("".join(g + d for g, d in zip(gs, divs)))
        seg_words.append("".join(x + d for x, d in zip(ss, divs)))
    return " ".join(gl_words), " ".join(seg_words)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--data", default=None, help="override JSONL path")
    ap.add_argument("--langs", default=None, help="comma list of lang codes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beams", type=int, default=2)
    ap.add_argument("--nbest", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32", "fp16"])
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--task", default="t2sg", choices=["t2sg", "t2g"])
    ap.add_argument("--adapter", default="", help="LoRA adapter dir to apply on top of --model")
    ap.add_argument("--translation", default="keep", choices=["keep", "none", "shuffle"],
                    help="ablation: drop translations, or shuffle them across sentences of the same language")
    ap.add_argument("--lang_names", default="pg", choices=["pg", "st"])
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data or ROOT / f"data/{a.split}.jsonl", encoding="utf-8")]
    if a.langs:
        keep = set(a.langs.split(","))
        rows = [r for r in rows if r["lang"] in keep]
    if a.translation != "keep":
        import random as _r
        rng = _r.Random(0)
        by = {}
        for r in rows:
            by.setdefault(r["lang"], []).append(r)
        for l, rs in by.items():
            trs = [r["translation"] for r in rs]
            if a.translation == "shuffle":
                perm = trs[:]
                for _ in range(10):          # derangement-ish: avoid keeping the own translation
                    rng.shuffle(perm)
                    if all(x != y or not x for x, y in zip(perm, trs)) or len(trs) < 2:
                        break
            for r, t in zip(rs, perm if a.translation == "shuffle" else [""] * len(rs)):
                r["translation"] = t
    # longest first -> tight batches; restore order at the end
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["transcription"]))

    if a.dtype == "auto":
        a.dtype = "bf16" if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8 else "fp32"
    print("dtype", a.dtype, torch.cuda.get_device_name(), file=sys.stderr)
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[a.dtype]
    tok = AutoTokenizer.from_pretrained(a.model, use_fast=False)
    model = T5ForConditionalGeneration.from_pretrained(a.model, torch_dtype=dtype).cuda().eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()

    # resumable: results are appended to <out>.partial per batch; finished ids are skipped on restart
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(out.suffix + ".partial")
    done_rows = {}
    if partial.exists():
        for l in open(partial, encoding="utf-8"):
            try:
                d = json.loads(l)
                done_rows[d["id"]] = d
            except json.JSONDecodeError:
                pass
    results = [done_rows.get(r["id"]) for r in rows]
    order = [i for i in order if results[i] is None]
    print(f"resuming: {len(done_rows)} done, {len(order)} to go", file=sys.stderr)
    pf = open(partial, "a", encoding="utf-8")
    t0 = time.time()
    for bi in range(0, len(order), a.bs):
        idx = order[bi:bi + a.bs]
        prompts = [make_prompt(rows[i]["transcription"], rows[i]["translation"],
                               PG_LANG_NAME.get(rows[i]["lang"], rows[i]["language"]) if a.lang_names == "pg"
                               else rows[i]["language"], task=a.task) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        # byte-level: output is ~2-3x the input length in bytes
        max_new = min(a.max_new, int(enc["input_ids"].shape[1] * 2.5) + 64)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, num_beams=max(a.beams, a.nbest),
                                 num_return_sequences=a.nbest, output_scores=True, return_dict_in_generate=True)
        texts = tok.batch_decode(gen.sequences, skip_special_tokens=True)
        scores = gen.sequences_scores.tolist() if a.beams > 1 else [0.0] * len(texts)
        for j, i in enumerate(idx):
            cands = []
            for k in range(a.nbest):
                raw = texts[j * a.nbest + k].strip()
                g, s = parse_interleaved(raw)
                cands.append({"raw": raw, "glosses": g, "segmentation": s, "score": scores[j * a.nbest + k]})
            results[i] = {"id": rows[i]["id"], "lang": rows[i]["lang"], "glosses": cands[0]["glosses"],
                          "segmentation": cands[0]["segmentation"], "nbest": cands}
            pf.write(json.dumps(results[i], ensure_ascii=False) + "\n")
        pf.flush()
        done = bi + len(idx)
        el = time.time() - t0
        print(f"{done}/{len(order)}  {el/60:.1f} min  eta {el/done*(len(order)-done)/60:.1f} min", file=sys.stderr, flush=True)
    pf.close()
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
