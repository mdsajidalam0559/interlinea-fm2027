"""Synthetic convention shifts of a glossed corpus (used by exp1_shift.py).

A *tag atom* is a dot-separated piece of a morpheme gloss whose letters are all upper case (ERG, 3MINII, PDIR,
HITHER, Q), except the English words I and A.  A morpheme is *tag-only* if every atom of it is a tag atom.

  NAME  every tag atom is renamed by a fixed random bijection onto fresh three-letter upper-case codes that do not
        occur in the corpus (ERG -> KQD, DAT -> WUP, so go.PST -> go.XXX and PDIR.HITHER -> AAA.BBB).  Nothing else
        changes: the number and order of morphemes is identical, so the shift is undone exactly by renaming.
  SEG   suffix fusion: inside a word, every maximal run of two or more adjacent tag-only morphemes that follows the
        first lexical morpheme (or the first morpheme, if the word has no lexical one) and is joined by '-' is
        fused into one portmanteau morpheme, glosses joined by '.', and the corresponding morphs of the segmentation
        line are concatenated:  къан-ди-ар-ди-н / want-ERG-PL-ERG-GEN  ->  къан-диардин / want-ERG.PL.ERG.GEN.
        Prefixes, clitic ('=') boundaries and lexical morphemes are untouched.
Both are applied to the gloss (and segmentation) lines of the reference rows and of the evaluation gold alike;
transcription and translation are never changed, and the draft model's output is never changed.
"""
import random
import re

SEP = re.compile(r"([-=~])")
PUNCT_ONLY = re.compile(r"^[^\w?]+$")


def is_tag_atom(a):
    letters = "".join(c for c in a if c.isalpha())
    return bool(letters) and letters.isupper() and letters not in ("I", "A")


def tag_only(m):
    return bool(m) and all(is_tag_atom(a) for a in m.split("."))


def atoms_of(rows):
    s = set()
    for r in rows:
        for w in r["glosses"].split():
            for m in SEP.split(w)[::2]:
                s.update(a for a in m.split(".") if is_tag_atom(a))
    return s


def make_bijection(rows, seed=0):
    """Random bijection: tag atoms of `rows` -> fresh AAA-style codes absent from the corpus."""
    atoms = sorted(atoms_of(rows))
    rng = random.Random(seed)
    codes, used = [], set(atoms)
    while len(codes) < len(atoms):
        c = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(3))
        if c not in used:
            used.add(c)
            codes.append(c)
    return dict(zip(atoms, codes))


def rename_gloss(g, bij):
    out = []
    for w in g.split():
        if PUNCT_ONLY.match(w):
            out.append(w)
            continue
        parts = SEP.split(w)
        parts = [p if i % 2 else ".".join(bij.get(a, a) for a in p.split(".")) for i, p in enumerate(parts)]
        out.append("".join(parts))
    return " ".join(out)


def _fuse_word(gw, sw):
    """-> (gloss word, segmentation word or None, number of morphemes removed)."""
    gp = SEP.split(gw)
    gm, gs = gp[::2], gp[1::2]
    if len(gm) < 3:
        return gw, sw, 0
    sm = ss = None
    if sw is not None:
        sp = SEP.split(sw)
        if len(sp[::2]) == len(gm):
            sm, ss = sp[::2], sp[1::2]
    lex = [i for i, m in enumerate(gm) if not tag_only(m)]
    first = lex[0] if lex else 0
    og, osg, removed = [gm[0]], ([sm[0]] if sm else None), 0
    run = 0   # length of the current fusable run ending at the previous morpheme
    for i in range(1, len(gm)):
        fusable = i > first and tag_only(gm[i])
        if fusable and run >= 1 and gs[i - 1] == "-":
            og[-1] += "." + gm[i]
            if sm:
                osg[-1] += sm[i]
            removed += 1
            run += 1
        else:
            og += [gs[i - 1], gm[i]]
            if sm:
                osg += [ss[i - 1], sm[i]]
            run = 1 if fusable else 0
    return "".join(og), ("".join(osg) if sm else sw), removed


def fuse_row(r):
    """SEG shift of one row (returns a new dict)."""
    g = r["glosses"].split()
    s = r["segmentation"].split() if r.get("segmentation") else None
    if s is not None and len(s) != len(g):
        s = None
    og, osg = [], []
    for i, w in enumerate(g):
        a, b, _ = _fuse_word(w, s[i] if s else None)
        og.append(a)
        osg.append(b)
    r = dict(r)
    r["glosses"] = " ".join(og)
    if s is not None:
        r["segmentation"] = " ".join(osg)
    return r


def apply_shift(rows, cond, bij):
    """cond in {'orig', 'name', 'seg', 'name+seg'}."""
    out = []
    for r in rows:
        if "seg" in cond:
            r = fuse_row(r)
        if "name" in cond:
            r = dict(r)
            r["glosses"] = rename_gloss(r["glosses"], bij)
        out.append(r)
    return out
