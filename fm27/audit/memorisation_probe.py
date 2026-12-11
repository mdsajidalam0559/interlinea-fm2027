"""Memorisation probe for the released GlossLM / PolyGloss checkpoints (DESIGNED, NOT YET RUN -- needs a GPU).

Question: do the released checkpoints reproduce SIGMORPHON-2023 *test* sentences as well as sentences they were
trained on?  We probe only languages that are NOT part of ST2027 (Arapaho, Tsez, Uspanteko), so no ST2027 test
gold is touched anywhere; all gold comes from the public SIGMORPHON 2023 track2-uncovered files.

Expected exposure according to the released code / dataset cards (this is what the probe tests):
  lecslab/glosslm (v1; card says dataset = glosslm-corpus-split): `train` contains st_train_* of arp/ddo/usp;
      st_dev_* are in eval_ID, st_test_* in test_ID.            => clean model: train >> dev ~= test
  lecslab/polygloss-byt5-interleaved-2025-12-28: polygloss-code/src/dataset/prepare_dataset.py::_filter pools
      corpus train+dev and re-splits 90/10 for pretraining; test is held out.  => clean model: train ~= dev >> test
A model that had seen the test split would show   test ~= train   on the *novel* subset defined below.

Controls (all computed by this script):
  1. novel subset: dev/test sentences whose normalised transcription does not occur in any other split and
     that are not duplicated inside their own split (the SIGMORPHON data repeats many short sentences:
     e.g. 12% of Arapaho test transcriptions also occur in train).  Train sentences are likewise required to be
     absent from dev/test.  The headline numbers use only this subset.
  2. length control: exact match depends strongly on length, so we report >=4-word sentences separately and a
     length-matched comparison (train/dev re-weighted to the test word-count histogram).
  3. unseen-stem control: sentences whose gold gloss line contains a lexical stem gloss that occurs nowhere in the
     gold of the splits the model is documented to have seen (and not literally in the translation).  Exact
     sentence match on these is near-impossible without having seen the sentence -> most specific leak signal.
  4. optional --no_translation run: memorised sentences are still reproduced without the translation, whereas
     genuinely predicted stems need it; compare the drop per split.
  5. bootstrap 95% CIs on every rate; a two-sided permutation test for test-vs-train on the novel subset.
Positive control: the train split (and, for PolyGloss, dev) must show clearly higher exact match than a held-out
split; if train itself is not reproduced the probe has no power and nothing can be concluded.

Usage (GPU):
  python fm27/audit/memorisation_probe.py --model lecslab/polygloss-byt5-interleaved-2025-12-28
  python fm27/audit/memorisation_probe.py --model lecslab/glosslm
  python fm27/audit/memorisation_probe.py --model ... --no_translation          # control 4
  python fm27/audit/memorisation_probe.py --model ... --dry_run                 # CPU: build inputs, print sizes
  python fm27/audit/memorisation_probe.py --model ... --report_only             # re-print table from saved preds
Resumable: predictions are appended to paper/audit_extra/memprobe/<model>__<cond>.jsonl and skipped on restart.
"""
import argparse
import json
import pathlib
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
SIG = ROOT / "external/polygloss-code/data/raw/sigmorphon_st"
OUTDIR = ROOT / "paper/audit_extra/memprobe"
# folder: (code, Glottolog name used in the PolyGloss/GlossLM prompts, metalanguage)
LANGS = {"Arapaho": ("arp", "Arapaho", "English"), "Tsez": ("ddo", "Tsez", "English"),
         "Uspanteko": ("usp", "Uspanteco", "Spanish")}
FORBIDDEN = ("ST2027", "existing_set", "new_set")  # never read ST2027 files here


def norm(s):
    s = unicodedata.normalize("NFC", s or "").lower()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def fix_punc(s):
    """polygloss-code/data/process.py::standardize -- the form the corpora (and so the models) were built with."""
    for p in "?.!,":
        s = re.sub(r"(\w)" + re.escape(p) + r"(\s|$)", r"\1 " + p + r"\2", s)
    return s


def content_tokens(s):
    """Tokens that contain at least one word character (punctuation tokens are ignored when scoring)."""
    return [t for t in unicodedata.normalize("NFC", s or "").split() if re.search(r"\w", t)]


def parse_sigmorphon(path):
    assert not any(f in str(path) for f in FORBIDDEN)
    blocks, cur = [], {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            if cur:
                blocks.append(cur)
            cur = {}
            continue
        tag, _, val = line.partition(" ")
        cur[tag] = val
    if cur:
        blocks.append(cur)
    return blocks


def stems(gloss_line):
    """Lexical stem glosses = lower-case morpheme glosses (grammatical glosses are upper-case by convention)."""
    out = set()
    for w in content_tokens(gloss_line):
        for m in re.split(r"[-=]", w):
            if m and m == m.lower() and re.search(r"[^\W\d_]", m):
                out.add(m)
    return out


def build_items(n_train, n_eval, seed, seen_splits):
    """Returns the probe items with subset flags.  seen_splits = splits documented as training data."""
    rng = random.Random(seed)
    items = []
    for folder, (code, lname, meta) in LANGS.items():
        data = {}
        for split in ["train", "dev", "test"]:
            f = next((SIG / folder).glob(f"*-{split}-track2-uncovered"))
            data[split] = [b for b in parse_sigmorphon(f) if b.get("\\t") and b.get("\\g")]
        keyc = {sp: Counter(norm(b["\\t"]) for b in data[sp]) for sp in data}
        seen_stems = set()
        for sp in seen_splits:
            for b in data[sp]:
                seen_stems |= stems(b["\\g"])
        for split in ["train", "dev", "test"]:
            pool = []
            for i, b in enumerate(data[split]):
                k = norm(b["\\t"])
                others = [sp for sp in data if sp != split]
                novel = bool(k) and keyc[split][k] == 1 and all(keyc[sp][k] == 0 for sp in others)
                tr = b.get("\\l", "")
                tr_words = set(norm(tr).split())
                unseen = [s for s in stems(b["\\g"]) if s not in seen_stems
                          and not (set(re.split(r"[.\s]", s)) & tr_words)]
                if b["\\g"].lower().count("?"):  # '???' = unglossed in the source; not informative
                    continue
                pool.append(dict(
                    id=f"sig23_{code}_{split}_{i}", lang=code, language=lname, metalang=meta, split=split,
                    transcription=fix_punc(b["\\t"]), translation=tr,
                    gold_g=b["\\g"], gold_m=b.get("\\m", ""), n_words=len(content_tokens(b["\\t"])),
                    novel=novel, unseen_stem=bool(unseen) if split not in seen_splits else False))
            cap = n_train if split == "train" else n_eval
            # sample from the novel subset first (headline), then top up with non-novel for the "all" row
            nov = [p for p in pool if p["novel"]]
            rest = [p for p in pool if not p["novel"]]
            rng.shuffle(nov); rng.shuffle(rest)
            take = nov[:cap] + rest[:max(0, cap // 4)]
            items += take
    return items


def glosslm_prompt(transcription, translation, language, metalanguage):
    """GlossLM v1 template (polygloss-code/src/dataset/glosslm.t2g.prompt; identical to the lecslab/glosslm card)."""
    transcription = " ".join(transcription.split())
    translation = " ".join(translation.split()) if translation and translation.strip() else "None"
    return (f"Provide the glosses for the following transcription in {language}.\n\n"
            f"Transcription in {language}: {transcription}\nTranscription segmented: False\n"
            f"Translation in {metalanguage}: {translation}\n\nGlosses: ")


def run_inference(items, a, path):
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    from polygloss_infer import make_prompt, parse_interleaved

    is_glosslm = "glosslm" in a.model.lower()
    done = set()
    if path.exists():
        for l in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except json.JSONDecodeError:
                pass
    todo = sorted((it for it in items if it["id"] not in done), key=lambda it: -len(it["transcription"]))
    print(f"resuming: {len(done)} done, {len(todo)} to go", file=sys.stderr)
    if not todo:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.dtype == "auto":
        a.dtype = "bf16" if dev == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    tok = AutoTokenizer.from_pretrained("google/byt5-base" if is_glosslm else a.model, use_fast=False)
    model = T5ForConditionalGeneration.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as pf:
        for bi in range(0, len(todo), a.bs):
            batch = todo[bi:bi + a.bs]
            prompts = []
            for it in batch:
                tr = "" if a.no_translation else it["translation"]
                if is_glosslm:
                    prompts.append(glosslm_prompt(it["transcription"], tr, it["language"], it["metalang"]))
                else:
                    prompts.append(make_prompt(it["transcription"], tr, it["language"], it["metalang"], task="t2sg"))
            enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
            max_new = min(1024, int(enc["input_ids"].shape[1] * 2.5) + 64)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, num_beams=a.beams)
            for it, raw in zip(batch, tok.batch_decode(gen, skip_special_tokens=True)):
                raw = raw.strip()
                g, s = (raw, "") if is_glosslm else parse_interleaved(raw)
                pf.write(json.dumps({"id": it["id"], "raw": raw, "glosses": g, "segmentation": s},
                                    ensure_ascii=False) + "\n")
            pf.flush()
            n = bi + len(batch)
            el = time.time() - t0
            print(f"{n}/{len(todo)} {el/60:.1f} min, eta {el/n*(len(todo)-n)/60:.1f} min", file=sys.stderr, flush=True)


def boot_ci(xs, rng, B=2000):
    if not xs:
        return (float("nan"),) * 3
    n = len(xs)
    m = sum(xs) / n
    bs = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return m, bs[int(0.025 * B)], bs[int(0.975 * B)]


def perm_p(a, b, rng, B=5000):
    if not a or not b:
        return float("nan")
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    pool = a + b
    hit = 0
    for _ in range(B):
        rng.shuffle(pool)
        x, y = pool[:len(a)], pool[len(a):]
        hit += abs(sum(x) / len(x) - sum(y) / len(y)) >= obs - 1e-12
    return (hit + 1) / (B + 1)


def report(items, path, has_seg, out_json):
    preds = {}
    for l in open(path, encoding="utf-8"):
        try:
            d = json.loads(l)
            preds[d["id"]] = d
        except json.JSONDecodeError:
            pass
    rng = random.Random(0)
    rows = []
    for it in items:
        p = preds.get(it["id"])
        if p is None:
            continue
        gg, pg = content_tokens(it["gold_g"]), content_tokens(p["glosses"])
        em_g = int(gg == pg)
        wacc = sum(x == y for x, y in zip(gg, pg)) / max(len(gg), 1)
        em_s = int(content_tokens(it["gold_m"].lower()) == content_tokens(p["segmentation"].lower())) if has_seg else None
        rows.append({**it, "em_g": em_g, "wacc": wacc, "em_s": em_s,
                     "em_both": (em_g and em_s) if has_seg else None})
    print(f"scored {len(rows)}/{len(items)} items from {path.name}")
    table = {}
    hdr = f"{'lang':5}{'subset':22}{'split':6}{'n':>6}  {'EM gloss [95% CI]':24}{'word acc':>9}" + \
          (f"{'EM seg':>8}{'EM both':>9}" if has_seg else "")
    print(hdr); print("-" * len(hdr))
    for code in [v[0] for v in LANGS.values()] + ["ALL"]:
        L = [r for r in rows if code == "ALL" or r["lang"] == code]
        test_hist = Counter(min(r["n_words"], 12) for r in L if r["split"] == "test" and r["novel"])
        subsets = {
            "all sampled": lambda r: True,
            "novel": lambda r: r["novel"],
            "novel, >=4 words": lambda r: r["novel"] and r["n_words"] >= 4,
            "novel, unseen stem": lambda r: r["novel"] and (r["unseen_stem"] or r["split"] == "train"),
        }
        for sname, f in subsets.items():
            cells = {}
            for split in ["train", "dev", "test"]:
                S = [r for r in L if r["split"] == split and f(r)]
                m, lo, hi = boot_ci([r["em_g"] for r in S], rng)
                cells[split] = [r["em_g"] for r in S]
                wa = sum(r["wacc"] for r in S) / len(S) if S else float("nan")
                line = f"{code:5}{sname:22}{split:6}{len(S):6d}  {100*m:5.1f} [{100*lo:5.1f},{100*hi:5.1f}]      {100*wa:8.1f}"
                if has_seg and S:
                    line += f"{100*sum(r['em_s'] for r in S)/len(S):8.1f}{100*sum(bool(r['em_both']) for r in S)/len(S):9.1f}"
                print(line)
                table[f"{code}|{sname}|{split}"] = dict(n=len(S), em_gloss=m, ci=[lo, hi], word_acc=wa)
            if sname.startswith("novel"):
                p = perm_p(list(cells["test"]), list(cells["train"]), rng)
                p2 = perm_p(list(cells["test"]), list(cells["dev"]), rng)
                print(f"{'':5}{'':22}permutation p: test vs train = {p:.4f}, test vs dev = {p2:.4f}")
                table[f"{code}|{sname}|p_test_vs_train"] = p
                table[f"{code}|{sname}|p_test_vs_dev"] = p2
        # length-matched: re-weight train/dev novel items to the test word-count histogram
        tot = sum(test_hist.values())
        for split in ["train", "dev", "test"]:
            by = defaultdict(list)
            for r in L:
                if r["split"] == split and r["novel"]:
                    by[min(r["n_words"], 12)].append(r["em_g"])
            num = sum(test_hist[k] * (sum(v) / len(v)) for k, v in by.items() if k in test_hist)
            den = sum(test_hist[k] for k in by if k in test_hist)
            if den:
                print(f"{code:5}{'novel, length-matched':22}{split:6}{'':6}  {100*num/den:5.1f}   (covers {100*den/max(tot,1):.0f}% of test length mass)")
                table[f"{code}|novel, length-matched|{split}"] = dict(em_gloss=num / den, coverage=den / max(tot, 1))
        print()
    json.dump(table, open(out_json, "w"), indent=1)
    print("Reading guide: a clean checkpoint shows test clearly below the documented-seen split(s) on the novel\n"
          "subset (and ~0 on 'novel, unseen stem' for test); test ~= train there would indicate exposure to test.\n"
          "wrote", out_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lecslab/polygloss-byt5-interleaved-2025-12-28")
    ap.add_argument("--n_train", type=int, default=1000, help="novel train sentences sampled per language")
    ap.add_argument("--n_eval", type=int, default=1000, help="novel dev/test sentences sampled per language")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--beams", type=int, default=1, help="greedy by default: memorisation shows under greedy decoding")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--no_translation", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    a = ap.parse_args()

    is_glosslm = "glosslm" in a.model.lower()
    seen = ["train"] if is_glosslm else ["train", "dev"]
    items = build_items(a.n_train, a.n_eval, a.seed, seen)
    c = Counter((it["lang"], it["split"], "novel" if it["novel"] else "dup") for it in items)
    u = Counter((it["lang"], it["split"]) for it in items if it["novel"] and it["unseen_stem"])
    print("items:", dict(sorted(c.items())))
    print("novel items with a stem gloss unseen in", seen, ":", dict(sorted(u.items())))
    if a.dry_run:
        from polygloss_infer import make_prompt
        it = items[0]
        print("--- example prompt ---")
        print(glosslm_prompt(it["transcription"], it["translation"], it["language"], it["metalang"]) if is_glosslm
              else make_prompt(it["transcription"], it["translation"], it["language"], it["metalang"]))
        print("--- gold ---\n" + it["gold_g"] + "\n" + it["gold_m"])
        return
    OUTDIR.mkdir(parents=True, exist_ok=True)
    cond = "notrans" if a.no_translation else "trans"
    stem = f"{a.model.rstrip('/').split('/')[-1]}__{cond}__s{a.seed}"
    path = OUTDIR / f"{stem}.jsonl"
    if not a.report_only:
        run_inference(items, a, path)
    report(items, path, has_seg=not is_glosslm, out_json=OUTDIR / f"{stem}.table.json")


if __name__ == "__main__":
    main()
