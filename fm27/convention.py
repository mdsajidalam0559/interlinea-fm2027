"""Map predicted glosses onto a language's target glossing convention.

Two layers:
  1. generic rules (always safe): case-fold tags into the target inventory, expand person/number
     shorthands (1S->1SG, 3Pl->3PL), split/join of dotted compound tags.
  2. learned substitutions: align predicted vs gold morphemes on reference data (dev) and learn
     pred_tag -> gold_tag rewrites that are consistent (e.g. Amis AV->AF, PV->PF).

Evaluate honestly with leave-one-sentence-out over dev:
  python fm27/convention.py preds/pg_zs_dev.jsonl
"""

import json
import pathlib
import re
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLIT = re.compile(r"([-=~])")
PUNCT = re.compile(r"^[^\w?]+$")


def morphs(word):
    return SPLIT.split(word)  # keeps separators at odd indices


def is_tag(m):
    letters = re.sub(r"[^A-Za-z]", "", m)
    return bool(letters) and (letters.isupper() or re.fullmatch(r"\d?[A-Z][a-z]{1,3}\d?", m) is not None
                              or re.fullmatch(r"[123](S|Sg|Pl|P|D|Du|PL|SG)?(\.[A-Za-z]+)*", m) is not None)


PERSON = {"S": "SG", "Sg": "SG", "sg": "SG", "P": "PL", "Pl": "PL", "pl": "PL", "D": "DU", "Du": "DU"}


def expand_person(part):
    m = re.fullmatch(r"([123])(S|Sg|sg|P|Pl|pl|D|Du)", part)
    return m.group(1) + PERSON[m.group(2)] if m else part


class Convention:
    def __init__(self):
        self.inventory = defaultdict(set)      # lang -> set of gold gram tags (full morpheme strings)
        self.atoms = defaultdict(set)          # lang -> set of dot-separated atoms
        self.subs = defaultdict(dict)          # lang -> {pred morpheme: gold morpheme}

    # ---------------------------------------------------------- fitting
    def fit_inventory(self, rows):
        for r in rows:
            for w in r["glosses"].split():
                for m in morphs(w)[::2]:
                    if m and is_tag(m):
                        self.inventory[r["lang"]].add(m)
                        self.atoms[r["lang"]].update(m.split("."))
        return self

    def fit_subs(self, pairs, min_count=1, min_ratio=0.6):
        """pairs: list of (lang, pred_gloss_str, gold_gloss_str)."""
        cnt = defaultdict(lambda: defaultdict(Counter))
        for lang, p, g in pairs:
            pw, gw = self._words(p), self._words(g)
            if len(pw) != len(gw):
                continue
            for a, b in zip(pw, gw):
                am, bm = morphs(self.generic(lang, a))[::2], morphs(b)[::2]
                if len(am) != len(bm):
                    continue
                for x, y in zip(am, bm):
                    if is_tag(x) or is_tag(y):
                        cnt[lang][x][y] += 1
        for lang, d in cnt.items():
            for x, c in d.items():
                y, n = c.most_common(1)[0]
                if x != y and n >= min_count and n / sum(c.values()) >= min_ratio and x not in self.inventory[lang]:
                    self.subs[lang][x] = y
        return self

    # ---------------------------------------------------------- applying
    @staticmethod
    def _words(s):
        return [w for w in s.split() if not PUNCT.match(w)]

    def _fix_tag(self, lang, m):
        inv, atoms = self.inventory[lang], self.atoms[lang]
        if m in inv or not is_tag(m):
            return m
        parts = [expand_person(p) for p in m.split(".")]
        fixed = []
        for p in parts:
            up = p.upper()
            if p in atoms:
                fixed.append(p)
            elif up in atoms or (p[:1].isupper() and p[1:].islower() and len(p) <= 4):
                fixed.append(up)
            else:
                fixed.append(p)
        return ".".join(fixed)

    def generic(self, lang, word):
        out = []
        for i, m in enumerate(morphs(word)):
            out.append(m if i % 2 else self._fix_tag(lang, m))
        return "".join(out)

    def apply(self, lang, gloss):
        words = []
        for w in gloss.split():
            w = self.generic(lang, w)
            parts = morphs(w)
            parts = [p if i % 2 else self.subs[lang].get(p, p) for i, p in enumerate(parts)]
            words.append("".join(parts))
        return " ".join(words)


# -------------------------------------------------------------- evaluation
def loo_eval(pred_path, gold_path=ROOT / "data/dev.jsonl", train_path=ROOT / "data/train.jsonl"):
    sys.path.insert(0, str(ROOT / "fm27"))
    from evaluate import report

    gold = [json.loads(l) for l in open(gold_path, encoding="utf-8")]
    train = [json.loads(l) for l in open(train_path, encoding="utf-8")]
    preds = {json.loads(l)["id"]: json.loads(l) for l in open(pred_path, encoding="utf-8")}
    gold = [g for g in gold if g["id"] in preds]

    generic_only, loo = [], []
    by_lang = defaultdict(list)
    for g in gold:
        by_lang[g["lang"]].append(g)
    for lang, rows in by_lang.items():
        # inventory: train (same-lang) + other dev sentences; subs: learned from other dev sentences
        for i, g in enumerate(rows):
            others = rows[:i] + rows[i + 1:]
            c = Convention().fit_inventory([t for t in train if t["lang"] == lang] + others)
            generic_only.append({"id": g["id"], "glosses": c.apply(lang, preds[g["id"]]["glosses"])})
            c.fit_subs([(lang, preds[o["id"]]["glosses"], o["glosses"]) for o in others])
            loo.append({"id": g["id"], "glosses": c.apply(lang, preds[g["id"]]["glosses"])})
    print("== raw predictions");          raw = report(list(preds.values()), gold)
    print("\n== generic convention rules"); gen = report(generic_only, gold)
    print("\n== + learned substitutions (leave-one-out)"); lo = report(loo, gold)
    return raw, gen, lo


if __name__ == "__main__":
    loo_eval(sys.argv[1])
