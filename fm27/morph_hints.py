"""Evidence for unseen word forms (candidate C1, fm27/tuning/EVIDENCE_RULE.md): affixes attested in segmented
glossed rows are matched against an unattested word, and the remaining stem is looked up in the references and the
public dictionary. Same procedure for every language; nothing hand-written. Hints only: the LLM decides.

  hints = MorphHints(lang, refs, others)       # refs: reference rows (same source); others: other-source rows
  hints.lines(words, attested) -> ["- word: analysis ...", ...]
"""
import re
from collections import Counter, defaultdict

from convention import is_tag
from lexicon import key
from morph_lexicon import split_morphs

try:
    from dictionary import Dictionary
    DICT = Dictionary()
except Exception:  # dictionaries absent
    DICT = None

MAX_SUF, MAX_PRE, MIN_STEM = 3, 2, 2


def _norm(m):
    return key(m).strip("-=~").replace("’", "'")


class MorphHints:
    def __init__(self, lang, refs, others):
        self.lang = lang
        self.suf = defaultdict(lambda: defaultdict(Counter))   # surface -> source -> gloss counts
        self.pre = defaultdict(lambda: defaultdict(Counter))
        self.stem = defaultdict(lambda: defaultdict(Counter))
        for src, rows in (("ref", refs), ("other", others)):
            for r in rows:
                self._add(r, src)

    def _add(self, r, src):
        seg, gl = (r.get("segmentation") or "").split(), (r.get("glosses") or "").split()
        if not seg or len(seg) != len(gl):
            return
        for s, g in zip(seg, gl):
            ms, _ = split_morphs(s)
            gs, _ = split_morphs(g)
            if len(ms) != len(gs) or len(ms) < 1:
                continue
            lex = [i for i, x in enumerate(gs) if x and not is_tag(x)]
            if not lex:
                continue
            i = lex[0]
            self.stem[_norm(ms[i])][src][gs[i]] += 1
            for m, x in zip(ms[:i], gs[:i]):
                if _norm(m):
                    self.pre[_norm(m)][src][x] += 1
            for m, x in zip(ms[i + 1:], gs[i + 1:]):
                if _norm(m):
                    self.suf[_norm(m)][src][x] += 1

    @staticmethod
    def _usable(table, m):
        n = sum(sum(c.values()) for c in table[m].values())
        return len(m) >= 2 or n >= 2

    @staticmethod
    def _best(table, m):
        c = table[m]
        src = "ref" if c.get("ref") else "other"
        g, n = c[src].most_common(1)[0]
        return g, n, src

    def analyses(self, word, k=4):
        w = _norm(word)
        if len(w) < MIN_STEM + 1:
            return []
        found = []

        def strip_suf(stem, sufs):
            yield stem, sufs
            if len(sufs) >= MAX_SUF:
                return
            for m in self.suf:
                if stem.endswith(m) and len(stem) - len(m) >= MIN_STEM and self._usable(self.suf, m):
                    yield from strip_suf(stem[: -len(m)], [m] + sufs)

        for stem, sufs in strip_suf(w, []):
            pres = []
            s2 = stem
            for _ in range(MAX_PRE):
                cand = [m for m in self.pre if s2.startswith(m) and len(s2) - len(m) >= MIN_STEM and self._usable(self.pre, m)]
                if not cand:
                    break
                m = max(cand, key=len)
                pres.append(m); s2 = s2[len(m):]
            if not sufs and not pres:
                continue
            ref_hits = sum(1 for m in sufs if self.suf[m].get("ref")) + sum(1 for m in pres if self.pre[m].get("ref"))
            found.append((len(sufs) + len(pres), ref_hits, sum(map(len, sufs + pres)), pres, s2, sufs))
        found.sort(key=lambda x: (-x[1], -x[0], -x[2]))
        out, seen = [], set()
        for _, _, _, pres, stem, sufs in found:
            sig = (tuple(pres), stem, tuple(sufs))
            if sig in seen:
                continue
            seen.add(sig)
            out.append((pres, stem, sufs))
            if len(out) == k:
                break
        return out

    def stem_evidence(self, stem):
        if stem in self.stem:
            g, n, src = self._best(self.stem, stem)
            return f"'{g}' ({'references' if src == 'ref' else 'other sources'} x{n})"
        if DICT is not None:
            hits = DICT.lookup(self.lang, stem, 2)
            if hits:
                return "dictionary: " + " | ".join(f"{f} = '{e[:50]}'" for f, e, _ in hits)
        return None

    def lines(self, words, attested=lambda w: False):
        out = []
        for w in words:
            if attested(w):
                continue
            an = self.analyses(w)
            if not an:
                continue
            parts = []
            for pres, stem, sufs in an:
                ev = self.stem_evidence(stem)
                if ev is None:              # stem-anchored: a hint needs a known stem as well as known affixes
                    continue
                segs = [p + "-" for p in pres] + [stem] + ["-" + s for s in sufs]
                gl = []
                for p in pres:
                    g, n, src = self._best(self.pre, p); gl.append(f"{p}- = {g} ({src} x{n})")
                for s in sufs:
                    g, n, src = self._best(self.suf, s); gl.append(f"-{s} = {g} ({src} x{n})")
                parts.append("".join(segs) + ": " + "; ".join(gl) + f"; stem {stem}: {ev}")
            if parts:
                out.append(f"- {w}: " + "  OR  ".join(parts))
        return out
