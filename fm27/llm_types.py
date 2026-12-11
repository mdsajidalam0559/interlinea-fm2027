"""Concordance-based TYPE glossing for languages whose test words repeat a lot (Amis, Tsou, Japhug).

For every word type not covered by the reference lexicon, show the LLM all sentences containing it (dev + test
transcriptions with their free translations -- unlabelled inputs) plus the gold reference examples, and ask for
one analysis. Leave-one-out on dev: fold i excludes dev sentence i from references and lexicon.

  python fm27/llm_types.py --split dev  --langs ami,tsu --backend dry
  python fm27/llm_types.py --split test --langs ami,tsu,jya --backend vllm --model Qwen/Qwen3-32B-AWQ
Output: preds/types_{split}.jsonl  rows {fold, lang, type, seg, gloss}
"""

import argparse
import json
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa: E402
from llm_gloss import NEW_LANGS, Backend, Retriever, load, parse_type_output, type_prompt  # noqa: E402
from polygloss_infer import parse_interleaved  # noqa: E402


def occurrences(rows):
    occ = defaultdict(list)       # (lang, key) -> [(row, word_index)]
    for r in rows:
        for i, w in enumerate(trans_words(r["transcription"])):
            k = key(w)
            if k:
                occ[(r["lang"], k)].append((r, i))
    return occ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--langs", default="ami,tsu")
    ap.add_argument("--drafts", default="preds/pg_zs_dev.jsonl,preds/pg_zs_test.jsonl")
    ap.add_argument("--backend", default="dry", choices=["dry", "vllm"])
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max_ctx", type=int, default=6)
    ap.add_argument("--k_refs", type=int, default=12, help="refs for languages with big train sets (retrieved)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    train, dev, test = (load(ROOT / f"data/{s}.jsonl") for s in ("train", "dev", "test"))
    langs = a.langs.split(",")
    drafts = {}
    for p in filter(None, a.drafts.split(",")):
        if pathlib.Path(ROOT / p).exists():
            for d in load(ROOT / p):
                d["glosses"], d["segmentation"] = parse_interleaved(d["nbest"][0]["raw"]) if "nbest" in d else (d["glosses"], "")
                drafts[d["id"]] = d
    occ = occurrences([r for r in dev + test if r["lang"] in langs])

    def draft_word(r, i):
        d = drafts.get(r["id"])
        if not d:
            return None
        g = gloss_words(d["glosses"])
        return g[i] if len(g) == len(trans_words(r["transcription"])) else None

    jobs = []   # (fold, lang, type, prompt)
    for lang in langs:
        dev_l = [r for r in dev if r["lang"] == lang]
        train_l = [t for t in train if t["lang"] == lang]
        retr = Retriever(train_l) if lang not in NEW_LANGS else None
        if a.split == "dev":
            folds = [(r["id"], [x for x in dev_l if x["id"] != r["id"]], [r]) for r in dev_l]
        else:
            folds = [("test", dev_l, [r for r in test if r["lang"] == lang])]
        for fold, refs_pool, targets in folds:
            lex = Lexicon().add(train_l, 0.2 if lang in NEW_LANGS else 1.0).add(refs_pool, 1.0)
            types = sorted({key(w) for r in targets for w in trans_words(r["transcription"])
                            if key(w) and not lex.lookup(lang, w, 1)})
            for t in types:
                ctx_rows = occ[(lang, t)]
                uniq = list({r["id"]: r for r, _ in ctx_rows}.values())
                contexts = [(r["transcription"], r["translation"]) for r in uniq[:a.max_ctx]]
                dg = [x for x in (draft_word(r, i) for r, i in ctx_rows) if x]
                if lang in NEW_LANGS:
                    refs = refs_pool
                else:
                    refs = retr.top(" ".join(c for c, _ in contexts), a.k_refs)
                jobs.append((fold, lang, t, type_prompt(lang, t, contexts, refs, lex, dg)))
    print(f"{len(jobs)} type prompts", {l: sum(j[1] == l for j in jobs) for l in langs})
    be = Backend(a.backend, a.model, a.tp, thinking=a.thinking)
    if a.backend == "dry":
        print(jobs[0][3][-2500:] if jobs else "no jobs")
        return
    outs = be.chat([j[3] for j in jobs], max_tokens=96)
    out = pathlib.Path(a.out or ROOT / f"preds/types_{a.split}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for (fold, lang, t, _), o in zip(jobs, outs):
            seg, gl = parse_type_output(o)
            f.write(json.dumps({"fold": fold, "lang": lang, "type": t, "seg": seg, "gloss": gl, "raw": o},
                               ensure_ascii=False) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
