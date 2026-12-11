"""Morpheme-level lexicon + segmental analyser for words the word-level lexicon does not cover.

Built from rows that have gold segmentation + glosses.  Every (surface allomorph, slot) -> gloss count is kept in
plain Counters so a held-out sentence can be removed and re-added exactly (cheap leave-one-out).

Slots: P = prefix (before the first lexical morph), S = stem, X = suffix (after the stem).
Surface allomorphs: gold segmentation is often an *underlying* form ("хтун-на" for surface "хтана"); morph
boundaries are projected onto the surface word through a character alignment, so the tables are keyed on what
actually appears in the transcription.

  python fm27/morph_lexicon.py --lang lez --word хтана        # show analyses using train+dev
"""

import difflib
import math
import pathlib
import re
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from convention import is_tag  # noqa: E402
from lexicon import gloss_words, key, trans_words  # noqa: E402

SEP = re.compile(r"([-=~])")
_DUBOIS = re.compile(r"(,_|\._|==|--|\.\.\.)")


def clean_seg(s: str) -> str:
    """Segmentation token without Du Bois marks / edge punctuation, lower-cased, separators kept."""
    s = _DUBOIS.sub("", s.lower()).strip(",.?!;:\"“”()[]").replace("^", "")
    return s


def norm(s: str) -> str:
    return re.sub(r"[-=~]", "", key(s))


def split_morphs(word: str):
    """'a-b=c' -> (['a','b','c'], ['-','='])"""
    parts = SEP.split(word)
    return parts[::2], parts[1::2]


def align_seg(t, s):
    """Pair transcription words with segmentation words.  Handles the Ainu layout where the transcription writes
    clitics as separate words ('siknu =an') but the segmentation joins them ('siknu=an').  Unpairable -> None."""
    if len(t) == len(s):
        return list(s)
    out, j = [], 0
    while len(out) < len(t):
        i = len(out)
        if j >= len(s):
            out.append(None)
            continue
        if norm(t[i]) == norm(s[j]):
            out.append(s[j]); j += 1
            continue
        done = False
        for k in (2, 3, 4):
            if i + k <= len(t) and norm("".join(t[i:i + k])) == norm(s[j]):
                pieces = _split_like(s[j], t[i:i + k])
                out.extend(pieces); j += 1
                done = True
                break
        if not done:
            out.extend([None] * (len(t) - len(out)))  # lost sync: give up on the rest of the row
    return out


def _split_like(segword, twords):
    """Cut one segmentation token into len(twords) pieces whose normalised forms match the transcription words."""
    morphs, seps = split_morphs(segword)
    out, m = [], 0
    for tw in twords:
        target, cur = norm(tw), ""
        start = m
        while m < len(morphs) and norm(cur) != target:
            cur += morphs[m]
            m += 1
        if norm(cur) != target:
            return [None] * len(twords)
        piece = "".join(morphs[x] + (seps[x] if x < m - 1 else "") for x in range(start, m))
        out.append(piece)
    return out if m == len(morphs) else [None] * len(twords)


def word_triples(row):
    """Yield (transcription word, segmentation word or None, gloss word) for a gold row; [] if words do not align."""
    t, g = trans_words(row["transcription"]), gloss_words(row["glosses"])
    if len(t) != len(g):
        return []
    s = trans_words(row["segmentation"]) if row.get("segmentation") else None
    s = align_seg(t, s) if s else [None] * len(t)
    return list(zip(t, s, g))


def project(surface: str, seg_morphs):
    """Project underlying morphs onto the surface string -> list of surface allomorphs (may contain '')."""
    under = "".join(seg_morphs)
    if under == surface:
        return list(seg_morphs)
    # map every underlying char index (0..len) to a surface index through the edit script
    pos = [0] * (len(under) + 1)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, under, surface, autojunk=False).get_opcodes():
        for i in range(i1, i2 + 1):
            if tag == "equal":
                pos[i] = j1 + (i - i1)
            else:
                # spread a replace/delete linearly so boundaries inside it land somewhere sensible
                pos[i] = j1 + round((i - i1) * (j2 - j1) / max(1, i2 - i1)) if i2 > i1 else j1
        pos[i2] = j2
    out, a, u = [], 0, 0
    for k, m in enumerate(seg_morphs):
        u += len(m)
        b = len(surface) if k == len(seg_morphs) - 1 else max(a, pos[u])
        out.append(surface[a:b])
        a = b
    return out


def slots(gloss_morphs):
    """Slot per morph: P before the first lexical gloss, S for lexical glosses, X after.  A word with no lexical
    gloss (function word such as 'DEM', '3SG-DAT') takes its first morph as stem."""
    lex = [i for i, g in enumerate(gloss_morphs) if g and not is_tag(g)]
    first, last = (lex[0], lex[-1]) if lex else (0, 0)
    return ["P" if i < first else ("X" if (i > last or (first < i < last and i not in lex)) else "S")
            for i in range(len(gloss_morphs))]


def analyse_gold(surface_word, seg_word, gloss_word):
    """-> list of (slot, surface allomorph, gloss, sep) or None.  sep = separator joining the morph to the stem side
    (after a prefix, before a suffix; '' for stems, except non-initial stems which carry their preceding sep)."""
    if not seg_word:
        return None
    sm, _ = split_morphs(clean_seg(seg_word))
    gm, gs = split_morphs(gloss_word)
    if len(sm) != len(gm) or not all(gm):
        return None
    surf = project(norm(surface_word), sm)
    sl = slots(gm)
    out = []
    for i, (slot, a, g) in enumerate(zip(sl, surf, gm)):
        sep = gs[i] if slot == "P" else (gs[i - 1] if i > 0 else "")
        out.append((slot, a, g, sep))
        out.append((slot + "U", norm(sm[i]), g, sep))
    return out


class MorphLexicon:
    def __init__(self, unk_base=8.0, unk_char=1.5, max_affixes=5):
        # P/S/X are keyed on surface allomorphs (for analyse); PU/SU/XU on the underlying morphs of the gold
        # segmentation line (for transfer: PolyGloss drafts are segmented in that same underlying notation)
        self.t = defaultdict(lambda: {k: defaultdict(Counter) for k in ("P", "S", "X", "PU", "SU", "XU")})
        self.tot = defaultdict(lambda: {k: defaultdict(float) for k in ("P", "S", "X", "PU", "SU", "XU")})
        self.n = defaultdict(float)          # lang -> number of analysed word tokens (weighted)
        self.maxlen = defaultdict(int)
        self.unk_base, self.unk_char, self.max_affixes = unk_base, unk_char, max_affixes

    # ------------------------------------------------------------ building
    def _update(self, rows, w):
        for r in rows:
            lang = r["lang"]
            for tw, sw, gw in word_triples(r):
                an = analyse_gold(tw, sw, gw)
                if not an:
                    continue
                self.n[lang] += w
                # compound / multi-stem words: also store the whole stem span is not attempted; morphs only
                for slot, a, g, sep in an:
                    if not a:
                        continue
                    c = self.t[lang][slot][a]
                    c[(g, sep)] += w
                    self.tot[lang][slot][a] += w
                    if c[(g, sep)] <= 1e-9:
                        del c[(g, sep)]
                    if self.tot[lang][slot][a] <= 1e-9:
                        del self.tot[lang][slot][a]
                        del self.t[lang][slot][a]
                    elif w > 0 and len(slot) == 1 and len(a) > self.maxlen[lang]:
                        self.maxlen[lang] = len(a)

    def add(self, rows, weight=1.0):
        self._update(rows, weight)
        return self

    def remove(self, rows, weight=1.0):
        self._update(rows, -weight)
        return self

    # ------------------------------------------------------------ lookup
    def top(self, lang, slot, surface):
        """-> (gloss, sep, share, count) of the most frequent gloss for this surface in this slot, or None."""
        c = self.t[lang][slot].get(surface)
        if not c:
            return None
        (g, sep), n = max(c.items(), key=lambda kv: kv[1])
        return g, sep, n / self.tot[lang][slot][surface], n

    def glosses(self, lang, slot, surface):
        c = self.t[lang][slot].get(surface)
        return {g for (g, _s) in c} if c else set()

    def tag_inventory(self, lang):
        return {g for slot in ("PU", "SU", "XU") for c in self.t[lang][slot].values() for (g, _s) in c if is_tag(g)}

    # ------------------------------------------------------------ analysis
    def _lp(self, lang, slot, a):
        n = self.tot[lang][slot].get(a)
        return math.log(n / (self.n[lang] + 1.0)) if n else None

    def analyse(self, lang, word, k=3, allow_unknown=True):
        """Best segmentations of `word` as P* S X*.  Returns up to k dicts:
        {score, gloss, seg, unknown (bool), stem (surface), stem_gloss, n_morphs, min_count}
        with an unknown stem glossed '???' (caller substitutes a stem gloss)."""
        w = norm(word)
        n = len(w)
        if not n or self.n[lang] <= 0:
            return []
        tb, ml = self.t[lang], self.maxlen[lang]
        # prefix chains: bp[i] = best (score, chain) covering w[:i]
        bp = [None] * (n + 1)
        bp[0] = (0.0, ())
        for i in range(1, n):
            best = None
            for h in range(max(0, i - ml), i):
                if bp[h] is None or len(bp[h][1]) >= self.max_affixes:
                    continue
                lp = self._lp(lang, "P", w[h:i])
                if lp is not None and (best is None or bp[h][0] + lp > best[0]):
                    best = (bp[h][0] + lp, bp[h][1] + (w[h:i],))
            bp[i] = best
        bx = [None] * (n + 1)
        bx[n] = (0.0, ())
        for j in range(n - 1, 0, -1):
            best = None
            for h in range(j + 1, min(n, j + ml) + 1):
                if bx[h] is None or len(bx[h][1]) >= self.max_affixes:
                    continue
                lp = self._lp(lang, "X", w[j:h])
                if lp is not None and (best is None or bx[h][0] + lp > best[0]):
                    best = (bx[h][0] + lp, (w[j:h],) + bx[h][1])
            bx[j] = best
        cands = []
        for i in range(n):
            if bp[i] is None:
                continue
            for j in range(i + 1, n + 1):
                if bx[j] is None:
                    continue
                stem = w[i:j]
                lp = self._lp(lang, "S", stem)
                unknown = lp is None
                if unknown:
                    if not allow_unknown:
                        continue
                    lp = -(self.unk_base + self.unk_char * len(stem))
                cands.append((bp[i][0] + lp + bx[j][0], unknown, bp[i][1], stem, bx[j][1]))
        cands.sort(key=lambda c: -c[0])
        out = []
        for score, unknown, pre, stem, suf in cands[:k]:
            gl, sg, mc = "", "", float("inf")
            for p in pre:
                g, sep, _sh, cnt = self.top(lang, "P", p)
                sep = sep or "-"
                gl += g + sep; sg += p + sep; mc = min(mc, cnt)
            if unknown:
                sgl = "???"
            else:
                sgl, _sep, _sh, cnt = self.top(lang, "S", stem)
                mc = min(mc, cnt)
            gl += sgl; sg += stem
            for x in suf:
                g, sep, _sh, cnt = self.top(lang, "X", x)
                sep = sep or "-"
                gl += sep + g; sg += sep + x; mc = min(mc, cnt)
            out.append({"score": score, "gloss": gl, "seg": sg, "unknown": unknown, "stem": stem, "stem_gloss": sgl,
                        "n_morphs": len(pre) + 1 + len(suf), "n_affix": len(pre) + len(suf),
                        "min_count": 0 if mc == float("inf") else mc, "pre": pre, "suf": suf})
        return out

    # ------------------------------------------------------------ affix transfer (idea b)
    def transfer(self, lang, gloss_word, seg_word, min_share=0.6, min_count=1.0, fix_stem=0, keys="surface",
                 rare=0.0):
        """fix_stem: 0 affixes only, 1 also stems of multi-morph words, 2 also single-morph words.
        Keep a draft's analysis but rewrite affix tags (optionally known stems) whose *surface* morph is in the
        morph lexicon with a dominant gloss that the draft did not use.  Returns (new gloss word, n changes)."""
        if not seg_word:
            return gloss_word, 0
        gm, gs = split_morphs(gloss_word)
        sm, _ = split_morphs(clean_seg(seg_word))
        if len(gm) != len(sm) or not all(gm):
            return gloss_word, 0
        sl = slots(gm)
        changed = 0
        for i, (slot, a, g) in enumerate(zip(sl, sm, gm)):
            a = norm(a)
            if slot == "S" and not (fix_stem == 2 or (fix_stem and len(gm) > 1)):
                continue
            tab = slot + "U" if keys != "surface" else slot
            hit = self.top(lang, tab, a)
            if not hit and keys == "both":
                tab = slot
                hit = self.top(lang, tab, a)
            if not hit:
                continue
            g2, _sep, share, cnt = hit
            if g2 == g or share < min_share or cnt < min_count:
                continue
            mine = sum(n for (x, _s), n in self.t[lang][tab][a].items() if x == g)
            if mine <= rare * self.tot[lang][tab][a]:   # rare=0: only when the draft's gloss was never seen here
                gm[i] = g2
                changed += 1
        return "".join(m + (gs[i] if i < len(gs) else "") for i, m in enumerate(gm)), changed


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--word", required=True)
    a = ap.parse_args()
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    rows = [r for r in load(ROOT / "data/train.jsonl") + load(ROOT / "data/dev.jsonl") if r["lang"] == a.lang]
    ml = MorphLexicon().add(rows)
    for c in ml.analyse(a.lang, a.word, k=5):
        print(f'{c["score"]:8.2f}  {c["seg"]:30s} {c["gloss"]}')
