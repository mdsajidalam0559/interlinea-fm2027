"""Same-source precedence in Core's word lexicon (rule: fm27/tuning/PRECEDENCE_RULE.md, written before this ran).
    python fm27/tuning/precedence.py      -> results/precedence.json (+ preds/splithalf_core_srcprec.jsonl,
                                             preds/v8_core_test_srcprec.jsonl, preds/hybrid_test_srcprec.jsonl)
"""
import collections, contextlib, io, json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
import morph_compose as mc
import splithalf as SH
from lexicon import Lexicon, gloss_words, key, trans_words
from glossing import evaluate_glosses

PRESET = "best"          # splithalf.py core default, with which preds/splithalf_core.jsonl was made (same as v7 for these languages)
LANGS = ["ami", "tsu", "eve", "ckb"]


def mer(p, g):
    return evaluate_glosses(predicted_glosses=[p], gold_glosses=[g])["morphemes"]["error_rate"]


def splithalf_core(over):
    train = SH.load(ROOT / "data/train.jsonl")
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    out = {}
    for seed, fold, lang, A, B in SH.splits():
        cfg = mc.lang_cfg(lang, PRESET, over)
        st = mc.LangState(lang, train, A, {k: v for k, v in draft.items() if k in {x["id"] for x in A}}, cfg)
        for r in B:
            g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, {}, collections.defaultdict(int), None)
            out[(seed, fold, r["id"])] = g if gloss_words(g) else "???"
    return out


def hybrid(lang, refs, r, cg, lg):            # = fm27/hybrid_splithalf.py:hybrid with minc 1
    lex = Lexicon().add(refs).d[lang]
    words = trans_words(r["transcription"])
    c, l = gloss_words(cg), gloss_words(lg)
    if not (len(c) == len(l) == len(words)):
        return lg
    return " ".join(a if key(w) in lex and sum(lex[key(w)].values()) >= 1 else b for w, a, b in zip(words, c, l))


def main():
    dev = {r["id"]: r for r in SH.load(ROOT / "data/dev.jsonl")}
    stored = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in SH.load(ROOT / "preds/splithalf_core.jsonl")}
    llm = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in SH.load(ROOT / "preds/splithalf_llm_generic_auto.jsonl")}
    cur = splithalf_core(None)
    same = sum(cur[k] == stored[k] for k in stored)
    print(f"sanity: regenerated current split-half Core equals stored on {same}/{len(stored)}")
    assert same == len(stored)
    cand = splithalf_core({"src_prec": True})
    with open(ROOT / "preds/splithalf_core_srcprec.jsonl", "w", encoding="utf-8") as f:
        for (seed, fold, i), g in cand.items():
            f.write(json.dumps({"id": i, "lang": dev[i]["lang"], "seed": seed, "fold": fold, "glosses": g}, ensure_ascii=False) + "\n")
    E = {k: {} for k in ("core", "core_srcprec", "hybrid", "hybrid_srcprec", "llm")}
    for seed, fold, lang, A, B in SH.splits():
        if lang not in ("ami", "tsu"):
            continue
        for r in B:
            k = (seed, fold, r["id"])
            if k not in llm:
                continue
            g = r["glosses"]
            for name, p in (("core", cur[k]), ("core_srcprec", cand[k]), ("llm", llm[k]),
                            ("hybrid", hybrid(lang, A, r, cur[k], llm[k])),
                            ("hybrid_srcprec", hybrid(lang, A, r, cand[k], llm[k]))):
                E[name][(seed, r["id"])] = mer(p, g)
    sh = SH.summarise(E, lambda i: dev[i]["lang"], ["ami", "tsu"], base="hybrid")
    cells = {(l, s): (sh[l][f"hybrid_{s}"], sh[l][f"hybrid_srcprec_{s}"]) for l in ("ami", "tsu") for s in ("random", "blocked")}
    c1 = all(new <= old for old, new in cells.values())
    c2 = sum(n for _, n in cells.values()) / 4 < sum(o for o, _ in cells.values()) / 4
    # leave-one-out on the four languages
    train, devl = mc.load(ROOT / "data/train.jsonl"), mc.load(ROOT / "data/dev.jsonl")
    loo = {}
    for name, over in (("current", None), ("src_prec", {"src_prec": True})):
        with contextlib.redirect_stdout(io.StringIO()):
            _, res = mc.run("dev", LANGS, str(ROOT / "preds/pg_zs_dev.jsonl"), "v7", overrides=over, quiet=True, data=(train, devl))
        loo[name] = {l: round(res[l]["MER"], 4) for l in LANGS}
    # test: Core with precedence, hybrid with the same LLM outputs, words changed in the main run
    import os
    env = dict(os.environ, FM27_DEV_DRAFT=str(ROOT / "preds/pg_zs_dev.jsonl"))
    out_core = ROOT / "preds/v8_core_test_srcprec.jsonl"
    code = ("import sys, json; sys.path.insert(0, 'fm27'); import morph_compose as mc; "
            f"p, _ = mc.run('test', {LANGS!r}, 'preds/pg_zs_b4_test.jsonl', 'v7', overrides={{'src_prec': True}}, quiet=True); "
            f"open({str(out_core)!r}, 'w', encoding='utf-8').writelines(json.dumps(x, ensure_ascii=False) + '\\n' for x in p)")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True, capture_output=True)
    hyb_new = ROOT / "preds/hybrid_test_srcprec.jsonl"
    old_core = {x["id"]: x["glosses"] for x in mc.load(ROOT / "preds/v7_main_core_core_test.jsonl")}
    new_core = {x["id"]: x["glosses"] for x in mc.load(out_core)}
    merged = ROOT / "preds/_v8_core_test_merged.jsonl"
    with open(merged, "w", encoding="utf-8") as f:
        for x in mc.load(ROOT / "preds/v7_main_core_core_test.jsonl"):
            if x["id"] in new_core:
                x = dict(x, glosses=new_core[x["id"]])
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    subprocess.run([sys.executable, "fm27/hybrid.py", "--core", str(merged), "--llm", "preds/llm_test_clean2_b4.jsonl",
                    "--out", str(hyb_new)], cwd=ROOT, check=True, capture_output=True)
    old_h = {x["id"]: x for x in mc.load(ROOT / "preds/hybrid_test.jsonl")}
    changed = collections.Counter(); sents = collections.Counter()
    for x in mc.load(hyb_new):
        a, b = gloss_words(old_h[x["id"]]["glosses"]), gloss_words(x["glosses"])
        n = sum(u != v for u, v in zip(a, b)) + abs(len(a) - len(b))
        changed[x["lang"]] += n; sents[x["lang"]] += n > 0
    out = {"splithalf": sh, "cells_hybrid_vs_candidate": {f"{l}_{s}": v for (l, s), v in cells.items()},
           "condition1_not_worse_anywhere": c1, "condition2_better_on_mean": c2,
           "adopt": bool(c1 and c2), "loo_core": loo,
           "test_main_run_words_changed": dict(changed), "test_main_run_sentences_changed": dict(sents)}
    print(json.dumps({k: v for k, v in out.items() if k != "splithalf"}, indent=1))
    json.dump(out, open(ROOT / "results/precedence.json", "w"), indent=1)


if __name__ == "__main__":
    main()
