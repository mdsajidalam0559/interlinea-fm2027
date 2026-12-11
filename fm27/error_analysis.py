"""Error analysis of a morph_compose configuration on dev (leave-one-out), per language.

For every dev word: which source produced it (lex / lex_amb / draft / morph / transfer / unk / keep_line) and, if wrong,
whether the stem, the grammatical tags, or the number of morphemes is wrong.  Errors are counted in morpheme edit
operations (what MER counts), so the shares say where the MER comes from.

  python fm27/error_analysis.py --draft preds/pg_zs_dev.jsonl --preset baseline [--langs lez,jya] [--examples 15]
"""

import argparse
import pathlib
import re
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from convention import is_tag  # noqa: E402
from lexicon import gloss_words  # noqa: E402
import morph_compose as mc  # noqa: E402


def morphemes(w):
    return [m for m in re.split(r"[-=]", w) if m]


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def kind(p, g):
    pm, gm = morphemes(p), morphemes(g)
    if len(pm) != len(gm):
        return "n_morphs"
    stem = any(x != y and not (is_tag(x) and is_tag(y)) for x, y in zip(pm, gm))
    gram = any(x != y and is_tag(x) and is_tag(y) for x, y in zip(pm, gm))
    return "stem+gram" if stem and gram else ("stem" if stem else "gram")


def analyse(draft, preset="baseline", langs=mc.ALL_LANGS, overrides=None, examples=0, data=None, quiet=False):
    traces = {}
    preds, res = mc.run("dev", langs, draft, preset, overrides, quiet=True, traces=traces, data=data)
    dev = {r["id"]: r for r in (data[1] if data else mc.load(ROOT / "data/dev.jsonl"))}
    out = {}
    by_lang = defaultdict(list)
    for p in preds:
        by_lang[p["lang"]].append(p)
    for lang, ps in by_lang.items():
        tok, err, kinds, ex = Counter(), Counter(), defaultdict(Counter), defaultdict(list)
        tot_err = tot_gold = 0
        for p in ps:
            g = dev[p["id"]]
            gw, pw, tr = gloss_words(g["glosses"]), gloss_words(p["glosses"]), traces[p["id"]]
            gm = [m for w in gw for m in morphemes(w)]
            tot_gold += len(gm)
            if len(tr) != len(gw) or len(pw) != len(gw):   # kept raw line or word-count mismatch
                e = lev([m for w in pw for m in morphemes(w)], gm)
                src = "keep_line" if tr and tr[0]["src"] == "keep_line" else "wordcount_mismatch"
                tok[src] += len(gm); err[src] += e; tot_err += e
                continue
            for t, a, b in zip(tr, pw, gw):
                e = lev(morphemes(a), morphemes(b))
                tok[t["src"]] += len(morphemes(b)); err[t["src"]] += e; tot_err += e
                if e:
                    k = kind(a, b)
                    kinds[t["src"]][k] += e
                    if len(ex[t["src"]]) < examples:
                        ex[t["src"]].append(f'{t["word"]}: pred {a} | gold {b}' + (f' | draft {t.get("draft")}' if t["src"] != "draft" else ""))
        out[lang] = dict(tok=tok, err=err, kinds=kinds, tot_err=tot_err, tot_gold=tot_gold, mer=res[lang]["MER"], ex=ex)
        if quiet:
            continue
        print(f'\n== {lang}  MER {res[lang]["MER"]:.3f}   gold morphemes {tot_gold}, edit ops {tot_err}')
        print(f'  {"source":20s} {"gold_m":>7s} {"errs":>6s} {"err_rate":>8s} {"share":>6s}   breakdown')
        for s, n in tok.most_common():
            bd = ", ".join(f"{k} {v}" for k, v in kinds[s].most_common())
            print(f'  {s:20s} {n:7d} {err[s]:6d} {err[s] / max(1, n):8.3f} {err[s] / max(1, tot_err):6.1%}   {bd}')
            for e in ex[s]:
                print("        ", e)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default=str(ROOT / "preds/pg_zs_dev.jsonl"))
    ap.add_argument("--preset", default="baseline")
    ap.add_argument("--langs", default=mc.ALL_LANGS)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--examples", type=int, default=0)
    a = ap.parse_args()
    analyse(a.draft, a.preset, a.langs, mc.parse_overrides(a.set), a.examples)
