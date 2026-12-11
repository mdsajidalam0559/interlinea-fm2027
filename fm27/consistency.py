"""Transductive consistency: vote over all occurrences of a word form (dev + test INPUTS; predictions only, no gold).

HONEST USE: pool only GOLD-FREE predictions (e.g. PolyGloss drafts). Voting over leave-one-out system outputs leaks
the held-out sentence's gold (its gold built the lexicon that produced the other sentences' predictions).

For each language and word key, collect the predicted gloss of every occurrence across the pooled prediction files;
if one gloss has share >= --share and count >= --count, rewrite minority occurrences to it.

  python fm27/consistency.py --target preds/pg_zs_dev.jsonl --pool preds/pg_zs_dev.jsonl preds/pg_zs_test.jsonl \
      --share 0.8 --count 5 --out preds/pg_zs_dev_vote.jsonl     # then run morph_compose with the voted draft
  Honest dev effect (zero-shot draft, morph_compose best): existing .115 -> .115, new .450 -> .442.
"""

import argparse
import json
import pathlib
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import gloss_words, key, trans_words  # noqa: E402


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--share", type=float, default=0.6)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--langs", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()

    # NB: dev and test share 382 ids (SIGMORPHON languages) -> inputs must be keyed per split.
    by_split = {s: {r["id"]: r for r in load(ROOT / f"data/{s}.jsonl")} for s in ("dev", "test")}
    split_of = lambda path: "test" if "test" in pathlib.Path(path).name else "dev"
    votes = defaultdict(Counter)
    seen = set()
    for p in a.pool:
        inputs = by_split[split_of(p)]
        for x in load(p):
            if (split_of(p), x["id"]) in seen or x["id"] not in inputs:
                continue
            seen.add((split_of(p), x["id"]))
            r = inputs[x["id"]]
            tw, gw = trans_words(r["transcription"]), gloss_words(x["glosses"])
            if len(tw) != len(gw):
                continue
            for w, g in zip(tw, gw):
                if key(w):
                    votes[(r["lang"], key(w))][g] += 1
    langs = set(a.langs.split(",")) if a.langs else None
    out, changed = [], Counter()
    inputs = by_split[split_of(a.target)]
    for x in load(a.target):
        r = inputs[x["id"]]
        tw, gw = trans_words(r["transcription"]), gloss_words(x["glosses"])
        if (langs is None or r["lang"] in langs) and len(tw) == len(gw):
            new = []
            for w, g in zip(tw, gw):
                c = votes.get((r["lang"], key(w)))
                if c:
                    top, n = c.most_common(1)[0]
                    if top != g and n >= a.count and n / sum(c.values()) >= a.share:
                        changed[r["lang"]] += 1
                        g = top
                new.append(g)
            x = {**{k: v for k, v in x.items() if k != "nbest"}, "glosses": " ".join(new)}
        out.append(x)
    print("rewritten words:", dict(changed))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for x in out:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    if a.eval:
        from evaluate import report
        gold = [inputs[x["id"]] for x in out if inputs[x["id"]].get("glosses")]
        return report(out, gold, quiet=False)


if __name__ == "__main__":
    main()
