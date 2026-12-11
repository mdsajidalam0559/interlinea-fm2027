"""Experiment 2, follow-up: why do other-annotator word-lexicon hits fail?   (seconds)

  python fm27/robustness/exp2_why.py     -> exp2_why.csv, exp2_why.md

For every development word token of Tsou / Amis that is found in a word lexicon built from (a) all other-annotator
rows of the language, (b) the other development sentences (leave-one-out), the most frequent reference gloss is
compared with the gold word gloss:
  exact         identical
  format        identical after lower-casing and removing everything but letters, digits and morpheme separators
  naming        same number of morphemes, all lexical morphemes equal (case-insensitive), only tag morphemes differ
  lexical       same number of morphemes, a lexical morpheme differs
  segmentation  different number of morphemes
"""
import csv
import re
from collections import Counter

from rcommon import NAMES, OUT, ROOT, load, mc
from convention import is_tag
from lexicon import Lexicon, gloss_words, trans_words

CATS = ["exact", "format", "naming", "lexical", "segmentation"]


def category(ref, gold):
    if ref == gold:
        return "exact"
    f = lambda s: re.sub(r"[^\w\-=~]", "", s.lower())
    if f(ref) == f(gold):
        return "format"
    a, b = re.split(r"[-=~]", ref), re.split(r"[-=~]", gold)
    if len(a) != len(b):
        return "segmentation"
    for x, y in zip(a, b):
        if x.lower() != y.lower() and not (is_tag(x) and is_tag(y)):
            return "lexical"
    return "naming"


def main():
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    rows, md = [], ["| language | references | word tokens | covered | exact | format | naming | lexical | segmentation |",
                    "|---|---|---|---|---|---|---|---|---|"]
    for lang in ("tsu", "ami"):
        D = [mc.clean_row(r) for r in dev if r["lang"] == lang]
        other = [mc.clean_row(r) for r in train if r["lang"] == lang]
        for name in ("other-annotator (all)", "same-annotator (LOO)"):
            c, n = Counter(), 0
            for i, r in enumerate(D):
                lex = Lexicon().add(other if name.startswith("other") else D[:i] + D[i + 1:])
                t, g = trans_words(r["transcription"]), gloss_words(r["glosses"])
                if len(t) != len(g):
                    continue
                n += len(t)
                for w, gw in zip(t, g):
                    h = lex.lookup(lang, w, 1)
                    if h:
                        c[category(h[0][0], gw)] += 1
            cov = sum(c.values())
            rows.append(dict(lang=lang, refs=name, tokens=n, covered=cov, **{k: c[k] for k in CATS}))
            md.append(f"| {NAMES[lang]} | {name} | {n} | {cov} ({cov / n:.0%}) | " +
                      " | ".join(f"{c[k]} ({c[k] / max(1, cov):.0%})" for k in CATS) + " |")
    with open(OUT / "exp2_why.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "exp2_why.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
