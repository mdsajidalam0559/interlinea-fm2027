"""Compose word-level sources into final glosses:  reference lexicon > LLM type gloss > drafts (convention-mapped).

  python fm27/compose.py --split dev  --langs ami,tsu,eve,ckb --draft preds/pg_zs_dev.jsonl [--types preds/types_dev.jsonl]
  python fm27/compose.py --split test --langs ami,tsu,eve,ckb,jya --draft preds/pg_zs_test.jsonl --types preds/types_test.jsonl --out preds/compose_test.jsonl

For dev, everything is leave-one-sentence-out (lexicon, convention substitutions, type folds).
"""

import argparse
import json
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from convention import Convention  # noqa: E402
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa: E402
from llm_gloss import NEW_LANGS, load  # noqa: E402
from polygloss_infer import parse_interleaved  # noqa: E402


class _Identity:
    def apply(self, lang, g):
        return g


IDENTITY = _Identity()


def align_draft(words, dgloss, dseg):
    """Map draft gloss words onto transcription words using the draft's own segmentation (monotonic, key match).
    Returns list (len(words)) of gloss-or-None."""
    import re as _re
    out = [None] * len(words)
    if not dseg or len(dseg) != len(dgloss):
        return out
    dk = [key(_re.sub(r"[-=~<>]", "", x)) for x in dseg]
    wk = [key(w) for w in words]
    k = 0
    for j, w in enumerate(wk):
        for kk in range(k, min(len(dk), k + 4)):
            if dk[kk] and (dk[kk] == w or (len(w) > 3 and (dk[kk].startswith(w[:4]) or w.startswith(dk[kk][:4])))):
                out[j] = dgloss[kk]
                k = kk + 1
                break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--langs", default="ami,tsu,eve,ckb")
    ap.add_argument("--draft", required=True, help="PolyGloss (or other) predictions JSONL")
    ap.add_argument("--sent", default="", help="optional LLM sentence-mode predictions; used instead of draft")
    ap.add_argument("--types", default="")
    ap.add_argument("--train_w", type=float, default=0.2)
    ap.add_argument("--no_lex", action="store_true")
    ap.add_argument("--min_count", type=float, default=0, help="trust lexicon only if top gloss weight >= this")
    ap.add_argument("--min_share", type=float, default=0, help="... and top gloss share >= this")
    ap.add_argument("--out", default="")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--misalign", default="align", choices=["align", "keep"])
    a = ap.parse_args(argv)

    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    target = dev if a.split == "dev" else load(ROOT / "data/test.jsonl")
    langs = a.langs.split(",")
    target = [r for r in target if r["lang"] in langs]

    def read_preds(p):
        d = {}
        for x in load(p):
            if "nbest" in x:
                x["glosses"] = parse_interleaved(x["nbest"][0]["raw"])[0]
            d[x["id"]] = x
        return d

    draft = read_preds(a.draft)
    sent = read_preds(a.sent) if a.sent else {}
    draft_dev = read_preds(a.draft.replace("_test", "_dev")) if a.split == "test" else draft
    types = defaultdict(dict)
    if a.types:
        for t in load(a.types):
            if t.get("gloss"):
                types[(t["fold"], t["lang"])][t["type"]] = t["gloss"]

    preds, stats = [], defaultdict(lambda: defaultdict(int))
    cache = {}
    for r in target:
        lang = r["lang"]
        if lang not in cache:   # per-language state built once; dev rows removed/re-added for LOO
            dev_l = [x for x in dev if x["lang"] == lang]
            train_l = [t for t in train if t["lang"] == lang]
            tw = a.train_w if lang in NEW_LANGS else 1.0
            lex_full = Lexicon().add(train_l, tw).add(dev_l, 1.0)
            conv_static = None if lang in NEW_LANGS else IDENTITY  # PolyGloss already uses these conventions
            cache[lang] = (dev_l, lex_full, conv_static)
        dev_l, lex, conv_static = cache[lang]
        held = [r] if (a.split == "dev" and r["id"] in {x["id"] for x in dev_l}) else []
        refs = [x for x in dev_l if x["id"] != r["id"]]
        fold = r["id"] if a.split == "dev" else "test"
        lex.remove(held)
        if conv_static is not None:
            conv = conv_static
        else:   # small new-language dev sets: refit inventory + substitutions on the other sentences
            conv = Convention().fit_inventory(refs)
            conv.fit_subs([(lang, draft_dev[o["id"]]["glosses"], o["glosses"]) for o in refs if o["id"] in draft_dev])
        src = sent.get(r["id"]) or draft.get(r["id"], {"glosses": ""})
        words = trans_words(r["transcription"])
        dw = [conv.apply(lang, w) for w in gloss_words(src["glosses"])]
        out = []
        if len(dw) != len(words) and dw:
            aligned = align_draft(words, dw, trans_words(src.get("segmentation", "") or ""))
            if a.misalign == "keep" or sum(x is not None for x in aligned) < 0.7 * len(words):
                # cannot align word-by-word: keep the whole draft line (never degrade to ???)
                stats[lang]["misaligned_keep"] += 1
                lex.add(held)
                preds.append({"id": r["id"], "lang": lang, "glosses": " ".join(dw)})
                continue
            stats[lang]["misaligned_aligned"] += 1
            dw = [x if x is not None else "???" for x in aligned]
        for j, w in enumerate(words):
            hit = None if a.no_lex else lex.lookup(lang, w, 10)
            if hit and len(dw) == len(words):
                tot = sum(n for _, n in hit)
                if hit[0][1] < a.min_count or hit[0][1] / tot < a.min_share:
                    hit = None
            if hit:
                out.append(hit[0][0]); stats[lang]["lex"] += 1
            elif key(w) in types[(fold, lang)]:
                out.append(conv.apply(lang, types[(fold, lang)][key(w)])); stats[lang]["type"] += 1
            elif len(dw) == len(words):
                out.append(dw[j]); stats[lang]["draft"] += 1
            else:
                out.append("???"); stats[lang]["unk"] += 1
        lex.add(held)
        preds.append({"id": r["id"], "lang": lang, "glosses": " ".join(out) or "???"})

    if not a.quiet:
        print("sources:", {l: dict(v) for l, v in stats.items()})
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print("wrote", a.out)
    if a.split == "dev":
        from evaluate import report
        return report(preds, target, quiet=a.quiet)


if __name__ == "__main__":
    main()
