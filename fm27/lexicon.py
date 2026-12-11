"""Word-level lexicon built from glossed rows, with source weighting and punctuation-insensitive keys.

Used (a) as a standalone predictor and (b) as evidence for the LLM prompt.

  python fm27/lexicon.py          # leave-one-sentence-out eval on new-language dev
"""

import json
import pathlib
import re
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUNCT_ONLY = re.compile(r"^[^\w?]+$")
# Du Bois discourse-transcription marks attached to words in Amis/Tsou: , . ,_ ._ == -- ... ^ ?
EDGE = re.compile(r"^[\^\.\"“”'‘’(\[]*(?=\w)|(?<=\w)[,\._=\-?!\"“”)\]:;]*$")


def key(word: str) -> str:
    w = word.lower()
    w = re.sub(r"(,_|\._|==|--|\.\.\.)", "", w)
    w = w.strip(",.?!;:\"“”()[]")
    w = w.lstrip("^").replace("^", "")
    return w


def gloss_words(g):
    return [w for w in g.split() if not (PUNCT_ONLY.match(w) and "?" not in w)]


def trans_words(t):
    return [w for w in t.split() if not PUNCT_ONLY.match(w)]


class Lexicon:
    def __init__(self):
        self.d = defaultdict(lambda: defaultdict(Counter))      # lang -> key -> gloss -> weight
        self.seg = defaultdict(lambda: defaultdict(Counter))    # lang -> key -> segmentation -> weight

    def add(self, rows, weight=1.0):
        for r in rows:
            t, g = trans_words(r["transcription"]), gloss_words(r["glosses"])
            s = trans_words(r["segmentation"]) if r.get("segmentation") else None
            if len(t) != len(g):
                continue
            for i, (w, gl) in enumerate(zip(t, g)):
                k = key(w)
                if not k:
                    continue
                self.d[r["lang"]][k][gl] += weight
                if s and len(s) == len(t):
                    self.seg[r["lang"]][k][re.sub(r"(,_|\._|==|--)", "", s[i]).strip(",.")] += weight
        return self

    def remove(self, rows, weight=1.0):
        """Exact inverse of add() -- for cheap leave-one-out."""
        for r in rows:
            t, g = trans_words(r["transcription"]), gloss_words(r["glosses"])
            if len(t) != len(g):
                continue
            for w, gl in zip(t, g):
                k = key(w)
                if not k:
                    continue
                c = self.d[r["lang"]][k]
                c[gl] -= weight
                if c[gl] <= 1e-9:
                    del c[gl]
                if not c:
                    del self.d[r["lang"]][k]
        return self

    def lookup(self, lang, word, n=3):
        c = self.d[lang].get(key(word))
        return c.most_common(n) if c else []

    def predict(self, lang, transcription, unk="???"):
        out = []
        for w in trans_words(transcription):
            hits = self.lookup(lang, w, 1)
            out.append(hits[0][0] if hits else unk)
        return " ".join(out) or unk

    def coverage(self, lang, transcription):
        ws = trans_words(transcription)
        return sum(bool(self.lookup(lang, w, 1)) for w in ws) / max(1, len(ws))


def loo_eval():
    sys.path.insert(0, str(ROOT / "fm27"))
    from evaluate import report
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    langs = ["ami", "tsu", "eve", "ckb"]
    for train_w in (0.0, 0.2, 1.0):
        preds, gold = [], []
        cov = Counter()
        for lang in langs:
            rows = [r for r in dev if r["lang"] == lang]
            for i, r in enumerate(rows):
                lex = Lexicon().add([t for t in train if t["lang"] == lang], weight=train_w) if train_w else Lexicon()
                lex.add(rows[:i] + rows[i + 1:], weight=1.0)
                preds.append({"id": r["id"], "glosses": lex.predict(lang, r["transcription"])})
                gold.append(r)
                cov[lang] += lex.coverage(lang, r["transcription"]) / len(rows)
        print(f"\n== LOO dev-lexicon, train weight {train_w}   coverage:", {k: round(v, 2) for k, v in cov.items()})
        report(preds, gold)


if __name__ == "__main__":
    loo_eval()
