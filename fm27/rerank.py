"""Rerank PolyGloss n-best candidates with lexicon evidence (no trained weights -> nothing to overfit).

Two levels, both used from morph_compose.py (setting rerank=sent | word | sent+word):
  * pick(st, row, src, conv): sentence level.  Choose the candidate with, in order of priority,
      (1) the right number of words, (2) most words agreeing with a trusted word-lexicon gloss minus morph pairs
      contradicting the morph lexicon, (3) the model's own rank.
  * word_alternatives(...)/pick_word(...): word level.  For a word not covered by the lexicon, look at the glosses
      the *other* word-count-compatible candidates give to the same position and take the one with the fewest
      morph (surface, gloss) pairs that contradict the morph lexicon; ties -> model rank (so top-1 by default).

Standalone evaluation (LOO on dev):
  python fm27/rerank.py --draft preds/pg_zs_dev.jsonl
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import gloss_words, trans_words  # noqa: E402
from morph_lexicon import clean_seg, norm, slots, split_morphs  # noqa: E402


def consistency(st, gloss_word, seg_word):
    """(attested, contradicted, unknown) morph pairs of a draft word w.r.t. the morph lexicon."""
    if not seg_word:
        return 0, 0, 0
    gm, _ = split_morphs(gloss_word)
    sm, _ = split_morphs(clean_seg(seg_word))
    if len(gm) != len(sm) or not all(gm):
        return 0, 0, 0
    att = bad = unk = 0
    for slot, a, g in zip(slots(gm), sm, gm):
        known = st.mlex.glosses(st.lang, slot + "U", norm(a)) or st.mlex.glosses(st.lang, slot, norm(a))
        if not known:
            unk += 1
        elif g in known:
            att += 1
        else:
            bad += 1
    return att, bad, unk


def _cand_words(st, cand, conv):
    return [conv.apply(st.lang, w) for w in gloss_words(cand.get("glosses", ""))], \
        trans_words(cand.get("segmentation", "") or "")


def pick(st, row, src, conv):
    """Sentence-level choice among src['nbest']; returns a draft dict (glosses, segmentation, nbest)."""
    words = trans_words(row["transcription"])
    best, best_key = src, None
    for rank, c in enumerate(src["nbest"]):
        dw, ds = _cand_words(st, c, conv)
        ok = len(dw) == len(words)
        agree = bad = 0
        if ok:
            segs = ds if len(ds) == len(dw) else [None] * len(dw)
            for w, g, s in zip(words, dw, segs):
                hit = st.lex.lookup(st.lang, w, 10)
                if hit:
                    agree += g in {x for x, _ in hit}
                else:
                    bad += consistency(st, g, s)[1]
        k = (ok, agree - bad, -rank)
        if best_key is None or k > best_key:
            best_key, best = k, {"glosses": c["glosses"], "segmentation": c["segmentation"], "nbest": src["nbest"]}
    return best


def word_alternatives(st, row, src, conv):
    """-> per word position, list of (gloss, seg) from candidates whose word count matches (rank order, unique)."""
    words = trans_words(row["transcription"])
    alts = [[] for _ in words]
    for c in src.get("nbest", []):
        dw, ds = _cand_words(st, c, conv)
        if len(dw) != len(words) or len(ds) != len(words):
            continue
        for j, pair in enumerate(zip(dw, ds)):
            if pair not in alts[j]:
                alts[j].append(pair)
    return alts


def pick_word(st, alts, current):
    """Fewest contradicted morph pairs wins; ties keep the earlier (higher-ranked) alternative."""
    if len(alts) < 2:
        return current
    best = min(range(len(alts)), key=lambda i: (consistency(st, *alts[i])[1], i))
    return alts[best]


if __name__ == "__main__":
    import argparse
    import morph_compose as mc
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default=str(ROOT / "preds/pg_zs_dev.jsonl"))
    ap.add_argument("--langs", default=mc.ALL_LANGS)
    ap.add_argument("--preset", default="baseline")
    a = ap.parse_args()
    for mode in ("off", "sent", "word", "sent+word"):
        print(f"\n== rerank={mode}")
        mc.run("dev", a.langs, a.draft, a.preset, {"rerank": mode})
