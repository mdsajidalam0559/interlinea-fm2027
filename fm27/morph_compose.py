"""compose.py + morpheme-level back-off for words the word lexicon does not cover.

Per word:  trusted word-lexicon hit  >  (LLM type gloss)  >  back-off, where the back-off combines
  * the PolyGloss draft word (convention-mapped, optionally the n-best candidate picked by rerank.py),
  * a morph-lexicon analysis (DP over known prefixes/stems/suffixes, morph_lexicon.MorphLexicon.analyse),
  * affix transfer (draft stem kept, affix tags rewritten from the morph lexicon when the surface affix matches).

Dev is strictly leave-one-sentence-out: the held-out sentence is removed from the word lexicon, the morph lexicon
and (new languages) the convention fit before it is predicted, and re-added afterwards.

  python fm27/morph_compose.py --split dev --draft preds/pg_zs_dev.jsonl --out preds/core_best_dev.jsonl
  python fm27/morph_compose.py --split test --draft preds/pg_zs_test.jsonl --out preds/core_best_test.jsonl
  python fm27/morph_compose.py --split dev --draft preds/pg_zs_dev.jsonl --preset baseline      # = compose.py best
Per-language settings come from PRESETS[--preset]; any --set key=value overrides them for all languages.
"""

import argparse
import json
import os
import pathlib
import re
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from convention import Convention, is_tag  # noqa: E402
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa: E402
from morph_lexicon import MorphLexicon, split_morphs  # noqa: E402
from polygloss_infer import parse_interleaved  # noqa: E402
from hygiene import jya_arrows  # noqa: E402

NEW_LANGS = {"ami", "tsu", "eve", "ckb"}      # same set as llm_gloss.NEW_LANGS (not imported: file under edit)
ALL_LANGS = "git,ain,lez,ntu,nyb,ami,eve,jya,ckb,tsu"

# ---------------------------------------------------------------------------------------------------- config
DEFAULT = dict(
    min_count=1.0, min_share=0.6,   # word-lexicon trust gate (as compose.py)
    misalign="align",               # align | keep | rebuild   (rebuild: never keep the raw line, go word by word)
    train_w=None,                   # None -> 0.2 for NEW_LANGS else 1.0
    tagmap=True,                    # NEW_LANGS: learned tag mapping + format normalisation (False: draft tags kept)
    src_prec=False,                 # NEW_LANGS: reference counts decide for word forms they attest (fm27/tuning/PRECEDENCE_RULE.md)
    amb="draft",                    # untrusted lexicon hit: draft | top | draft_if_cand (draft only if a lexicon cand.)
    morph="off",                    # off | known | known+unk
    m_min_count=1.0,                # every morph of an accepted analysis seen >= this often
    m_margin=0.0,                   # accepted analysis must beat the best unknown-stem analysis by this (log)
    m_agree_only=False,             # use morph analysis only when the draft word is missing/'???'
    m_single=True,                  # accept analyses consisting of one known stem (word seen only inside others)
    transfer="off",                 # off | affix | affix+stem (stems of multi-morph words) | all
    t_share=0.6, t_count=1.0,
    t_keys="surface",               # which morph table transfer consults: surface | underlying | both
    t_rare=0.0,                     # also overwrite a draft gloss seen for that morph in <= this share of cases
    unk_base=8.0, unk_char=1.5,
    rerank="off",                   # off | sent | word | sent+word : use draft n-best (rerank.py)
    punct_copy="auto",              # copy '?'-like tokens into the gloss line: True | False | auto (if gold does so)
    drop_noise=True,                # drop unglossed transcriber tokens (XX, (COUGH), <M ... M>) before everything
)

BASE = {  # compose.py best per-language settings (earlier per-language tuning)
    "git": dict(min_count=1, min_share=0.8), "ain": dict(min_count=1, min_share=0.6, misalign="keep"),
    "lez": dict(min_count=1, min_share=0.8), "ntu": dict(min_count=1, min_share=0.8),
    "nyb": dict(min_count=1, min_share=0.6), "ami": dict(min_count=0, min_share=0),
    "eve": dict(min_count=1, min_share=0.6), "jya": dict(min_count=3, min_share=0.9),
    "ckb": dict(min_count=1, min_share=0.6), "tsu": dict(min_count=0, min_share=0),
}
PRESETS = {"baseline": BASE, "best": BASE}   # "best" is replaced at the bottom of the file


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


class _Identity:
    def apply(self, lang, g):
        return g


def align_draft(words, dgloss, dseg):
    """Same algorithm as compose.align_draft (copied: compose.py is being edited concurrently)."""
    out = [None] * len(words)
    if not dseg or len(dseg) != len(dgloss):
        return out, out
    dk = [key(re.sub(r"[-=~<>]", "", x)) for x in dseg]
    wk = [key(w) for w in words]
    segs, k = [None] * len(words), 0
    for j, w in enumerate(wk):
        for kk in range(k, min(len(dk), k + 4)):
            if dk[kk] and (dk[kk] == w or (len(w) > 3 and (dk[kk].startswith(w[:4]) or w.startswith(dk[kk][:4])))):
                out[j], segs[j] = dgloss[kk], dseg[kk]
                k = kk + 1
                break
    return out, segs


NOISE = re.compile(r"^(\(*X{2,}\)*|\(+[A-Z]+\)*|[A-Z]+\)+|<[A-Z]{1,3}|[A-Z]{1,3}>)[,.?]*$")


def clean_row(r):
    """Remove transcriber noise tokens that the gold never glosses (Tsou/Amis 'XX', '((CLEAR THROAT))', '<M')."""
    t = r["transcription"].split()
    if not any(NOISE.match(w) for w in t):
        return r
    r = dict(r)
    r["transcription"] = " ".join(w for w in t if not NOISE.match(w))
    if r.get("segmentation"):
        r["segmentation"] = " ".join(w for w in r["segmentation"].split() if not NOISE.match(w))
    return r


def qmark_tokens(ws):
    return [w for w in ws if "?" in w and not any(ch.isalnum() for ch in w)]


def read_preds(p):
    d = {}
    for x in load(p):
        if "nbest" in x:
            for c in x["nbest"]:
                c["glosses"], c["segmentation"] = parse_interleaved(c["raw"])
            x["glosses"], x["segmentation"] = x["nbest"][0]["glosses"], x["nbest"][0]["segmentation"]
        d[x["id"]] = x
    return d


# ---------------------------------------------------------------------------------------------------- state
class PrecedenceLexicon:
    """Word lexicon in which the reference sentences decide for every word form they attest; other-source rows
    count only for forms absent from the references. add/remove act on the references (leave-one-out)."""

    def __init__(self, ref, other):
        self.ref, self.other = ref, other

    def add(self, rows, weight=1.0):
        self.ref.add(rows, weight); return self

    def remove(self, rows, weight=1.0):
        self.ref.remove(rows, weight); return self

    def lookup(self, lang, word, n=3):
        return self.ref.lookup(lang, word, n) or self.other.lookup(lang, word, n)


class LangState:
    """Everything needed to predict one language; hold()/release() implement leave-one-out."""

    def __init__(self, lang, train, dev, draft_dev, cfg, use_dev=True):
        self.lang, self.cfg = lang, cfg
        cl = clean_row if cfg["drop_noise"] else (lambda r: r)
        self.dev_l = [cl(x) for x in dev if x["lang"] == lang] if use_dev else []
        train_l = [cl(t) for t in train if t["lang"] == lang]
        self.punct_copy = cfg["punct_copy"]
        if self.punct_copy == "auto":   # does this corpus keep '?' as a gloss word?  (lez/ntu yes, imtvault no)
            yes = no = 0
            for r in train_l + self.dev_l:
                q = qmark_tokens(trans_words(r["transcription"]))
                if q:
                    if len(qmark_tokens(gloss_words(r["glosses"]))) == len(q):
                        yes += 1
                    else:
                        no += 1
            self.punct_copy = yes > no
        tw = cfg["train_w"] if cfg["train_w"] is not None else (0.2 if lang in NEW_LANGS else 1.0)
        if cfg.get("src_prec") and lang in NEW_LANGS:
            self.lex = PrecedenceLexicon(Lexicon().add(self.dev_l, 1.0), Lexicon().add(train_l, tw))
        else:
            self.lex = Lexicon().add(train_l, tw).add(self.dev_l, 1.0)
        self.mlex = MorphLexicon(cfg["unk_base"], cfg["unk_char"]).add(train_l, tw).add(self.dev_l, 1.0)
        self.draft_dev = draft_dev
        self.static_conv = None if (lang in NEW_LANGS and cfg.get("tagmap", True)) else _Identity()
        self._inv = None
        self._held = []

    def hold(self, row):
        self._held = [x for x in self.dev_l if x["id"] == row["id"]]   # the (cleaned) copy that was added
        self.lex.remove(self._held)
        self.mlex.remove(self._held)
        self._inv = None

    def release(self):
        self.lex.add(self._held)
        self.mlex.add(self._held)
        self._held, self._inv = [], None

    def conv(self, row):
        if self.static_conv is not None:
            return self.static_conv
        refs = [x for x in self.dev_l if x["id"] != row["id"]]
        c = Convention().fit_inventory(refs)
        c.fit_subs([(self.lang, self.draft_dev[o["id"]]["glosses"], o["glosses"]) for o in refs
                    if o["id"] in self.draft_dev])
        return c

    def inventory(self):
        if self._inv is None:
            self._inv = self.mlex.tag_inventory(self.lang)
        return self._inv


# ---------------------------------------------------------------------------------------------------- word level
def lexical_part(gloss_word):
    """Lexical (non-tag) morph glosses of a draft word, joined -- used as the stem gloss for unknown stems."""
    gm, _ = split_morphs(gloss_word)
    lex = [g for g in gm if g and not is_tag(g)]
    return lex[0] if lex else None


def backoff(st, word, d, dseg, cfg, stats):
    """Gloss for a word without a trusted lexicon hit.  d = draft gloss word or None."""
    lang = st.lang
    have_d = bool(d) and d != "???"
    if (cfg["morph"] != "off" and not (cfg["m_agree_only"] and have_d)) or not have_d:
        an = st.mlex.analyse(lang, word, k=6)
        known = [a for a in an if not a["unknown"]]
        best_unk = next((a for a in an if a["unknown"]), None)
        if known:
            a = known[0]
            ok = a["min_count"] >= cfg["m_min_count"] and (cfg["m_single"] or a["n_morphs"] > 1)
            if ok and best_unk is not None and a["score"] - best_unk["score"] < cfg["m_margin"]:
                ok = False
            if have_d and any(x["gloss"] == d for x in known):
                stats["draft=morph"] += 1
                return d, "draft"
            if ok or not have_d:
                stats["morph"] += 1
                return a["gloss"], "morph"
        if have_d and cfg["morph"] == "known+unk" and an and an[0]["unknown"] and an[0]["n_affix"] > 0 \
                and an[0]["min_count"] >= max(cfg["m_min_count"], 3):
            stem = lexical_part(d) if have_d else None
            if stem or not have_d:
                stats["morph_unk"] += 1
                return an[0]["gloss"].replace("???", stem or "???"), "morph_unk"
    if not have_d:
        stats["unk"] += 1
        return "???", "unk"
    if cfg["transfer"] != "off":
        d2, n = st.mlex.transfer(lang, d, dseg, cfg["t_share"], cfg["t_count"], fix_stem={"affix": 0, "affix+stem": 1, "all": 2}[cfg["transfer"]],
                                  keys=cfg["t_keys"], rare=cfg["t_rare"])
        if n:
            stats["transfer"] += 1
            return d2, "transfer"
    stats["draft"] += 1
    return d, "draft"


def predict_row(st, row, src, cfg, types=None, stats=None, trace=None):
    """-> gloss line.  src = draft dict (glosses, segmentation[, nbest]).  trace (list) receives per-word records."""
    lang = st.lang
    stats = stats if stats is not None else defaultdict(int)
    types = types or {}
    if cfg["drop_noise"]:
        row = clean_row(row)
    conv = st.conv(row)
    words = trans_words(row["transcription"])
    alts = None
    if cfg["rerank"] != "off" and src.get("nbest"):
        import rerank  # noqa: E402
        if "sent" in cfg["rerank"]:
            src = rerank.pick(st, row, src, conv)
        if "word" in cfg["rerank"]:
            alts = rerank.word_alternatives(st, row, src, conv)
    dw = [conv.apply(lang, w) for w in gloss_words(src.get("glosses", ""))]
    dseg = trans_words(src.get("segmentation", "") or "")
    if cfg["drop_noise"] and len(dseg) == len(dw) and any(NOISE.match(x) for x in dseg):
        keep = [i for i, x in enumerate(dseg) if not NOISE.match(x)]
        dw, dseg = [dw[i] for i in keep], [dseg[i] for i in keep]
    if len(dw) == len(words):
        dsg = dseg if len(dseg) == len(words) else [None] * len(words)
    elif dw:
        aligned, dsg = align_draft(words, dw, dseg)
        enough = sum(x is not None for x in aligned) >= 0.7 * len(words)
        if cfg["misalign"] == "keep" or (cfg["misalign"] == "align" and not enough):
            stats["misaligned_keep"] += 1
            if trace is not None:
                trace.append({"word": None, "src": "keep_line"})
            return " ".join(dw)
        stats["misaligned_aligned"] += 1
        dw = aligned
    else:
        dw, dsg = [None] * len(words), [None] * len(words)
    full = all(x is not None for x in dw)
    out = []
    for j, w in enumerate(words):
        hit = st.lex.lookup(lang, w, 10)
        trusted = bool(hit)
        if hit and full:   # compose.py only gates when the draft offers an alternative for every word
            tot = sum(n for _, n in hit)
            trusted = hit[0][1] >= cfg["min_count"] and hit[0][1] / tot >= cfg["min_share"]
        d = dw[j] if dw[j] not in (None, "???") else None
        dj = dsg[j]
        if alts is not None and d is not None and len(dw) == len(alts) and not trusted and (d, dj) in alts[j]:
            d, dj = rerank.pick_word(st, alts[j], (d, dj))
        if st.punct_copy and "?" in w and not any(ch.isalnum() for ch in w):
            g, s = w, "punct"
            stats["punct"] += 1
        elif trusted:
            g, s = hit[0][0], "lex"
            stats["lex"] += 1
        elif key(w) in types:
            g, s = conv.apply(lang, types[key(w)]), "type"
            stats["type"] += 1
        elif hit and (cfg["amb"] == "top" or d is None
                      or (cfg["amb"] == "draft_if_cand" and d not in {x for x, _ in hit})):
            g, s = hit[0][0], "lex_amb"
            stats["lex_amb"] += 1
        else:
            g, s = backoff(st, w, d, dj, cfg, stats)
        out.append(g)
        if trace is not None:
            trace.append({"word": w, "src": s, "pred": g, "draft": d, "lex": hit[:3] if hit else []})
    return " ".join(out) or "???"


# ---------------------------------------------------------------------------------------------------- driver
def lang_cfg(lang, preset="best", overrides=None):
    c = dict(DEFAULT)
    c.update(PRESETS[preset].get(lang, {}))
    c.update(overrides or {})
    return c


def run(split="dev", langs=ALL_LANGS, draft_path=None, preset="best", overrides=None, types_path="",
        quiet=False, traces=None, data=None):
    train, dev = data or (load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl"))
    target = dev if split == "dev" else load(ROOT / f"data/{split}.jsonl")
    langs = langs.split(",") if isinstance(langs, str) else langs
    draft = read_preds(draft_path) if draft_path else {}
    if split == "dev" or not draft_path:
        draft_dev = draft
    else:
        # The dev draft feeds the convention fit; it must exist (review F03: a missing file used to give {} silently).
        dd = pathlib.Path(os.environ.get("FM27_DEV_DRAFT") or str(draft_path).replace("_test", "_dev"))
        if not dd.exists() or dd == pathlib.Path(draft_path):
            raise SystemExit(f"missing dev draft {dd} for {draft_path}; set FM27_DEV_DRAFT=<dev draft jsonl>")
        draft_dev = read_preds(dd)
    types = defaultdict(dict)
    if types_path:
        for t in load(types_path):
            if t.get("gloss"):
                types[(t["fold"], t["lang"])][t["type"]] = t["gloss"]
    preds, stats = [], defaultdict(lambda: defaultdict(int))
    for lang in langs:
        cfg = lang_cfg(lang, preset, overrides)
        st = LangState(lang, train, dev, draft_dev, cfg)
        for r in [x for x in target if x["lang"] == lang]:
            if split == "dev":
                st.hold(r)
            tr = [] if traces is not None else None
            src = draft.get(r["id"], {"glosses": ""})
            g = predict_row(st, r, src, cfg,
                            types[(r["id"] if split == "dev" else "test", lang)], stats[lang], tr)
            if split == "dev":
                st.release()
            if lang == "jya":
                g = jya_arrows(g)
            if not gloss_words(g):
                g = "???"
            if traces is not None:
                traces[r["id"]] = tr
            preds.append({"id": r["id"], "lang": lang, "glosses": g, "segmentation": src.get("segmentation", "")})
    if not quiet:
        print("sources:", {l: dict(v) for l, v in stats.items()})
    res = None
    if split == "dev":
        from evaluate import report
        res = report(preds, [t for t in target if t["lang"] in langs], quiet=quiet)
    return preds, res


def parse_overrides(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        if k not in DEFAULT:
            raise SystemExit(f"unknown setting {k}; known: {sorted(DEFAULT)}")
        if v in ("True", "False"):
            v = v == "True"
        else:
            try:
                v = float(v)
            except ValueError:
                pass
        out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--langs", default=ALL_LANGS)
    ap.add_argument("--draft", default="", help="PolyGloss (or other) predictions JSONL; omit for lexicon+morph only")
    ap.add_argument("--types", default="")
    ap.add_argument("--preset", default="best", choices=sorted(PRESETS))
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides applied to every language")
    ap.add_argument("--out", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    preds, res = run(a.split, a.langs, a.draft or None, a.preset, parse_overrides(a.set), a.types, a.quiet)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print("wrote", a.out, len(preds))
    return res


# Recommended per-language settings.  One shared recipe for the languages where
# rewriting the draft helps -- lexicon trusted when its top gloss has >=90% share, otherwise the draft word if it is
# one of the lexicon's glosses, else the lexicon's top gloss; uncovered words = draft + morph transfer.
_T = dict(min_count=1, min_share=0.9, amb="draft_if_cand", transfer="all", t_count=1, t_share=0.6)
PRESETS["best"] = {
    "git": dict(_T), "lez": dict(_T), "ntu": dict(_T), "nyb": dict(_T), "jya": dict(_T),
    "ain": dict(BASE["ain"]),                              # PolyGloss saw Ainu dev: any rewrite looks worse; keep
    "ami": dict(_T, min_count=0, min_share=0), "tsu": dict(_T, min_count=0, min_share=0),
    "eve": dict(_T, min_count=0, min_share=0), "ckb": dict(_T, min_count=0, min_share=0),
}

# One rule per track (no per-language tuning): every language gets transfer + gated lexicon; languages with fewer than
# 100 same-annotator reference sentences (ami, tsu, eve, ckb) switch the lexicon gate off and get tag mapping.
PRESETS["uniform"] = {l: dict(_T, misalign="keep") for l in ("git", "ain", "lez", "ntu", "nyb", "jya")}
# (misalign="keep": when the draft's words cannot be aligned to the transcription, keep the whole draft line; one rule)
PRESETS["uniform"].update({l: dict(_T, min_count=0, min_share=0) for l in ("ami", "tsu", "eve", "ckb")})

# v7 main: the uniform rule plus the per-language changes that passed the selection rule fixed in
# fm27/tuning/select_settings.py (cross-fitted gain on 2-fold dev splits and paired bootstrap p < .05; results/tuning_selection.json).
# Only Ainu passed: without its training split (2 Dec ruling) morpheme transfer from 213 references hurts a draft model
# trained on this corpus; transfer off and the draft kept for untrusted words.
PRESETS["v7"] = {l: dict(c) for l, c in PRESETS["uniform"].items()}
PRESETS["v7"]["ain"] = dict(_T, misalign="keep", transfer="off", amb="draft")

if __name__ == "__main__":
    main()
