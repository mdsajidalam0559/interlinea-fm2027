"""Reliability-gated routing in the hybrid (rule: fm27/tuning/RELIABILITY_RULE.md, written before this ran).
    python fm27/tuning/reliability.py            -> results/reliability.json (decision computed as the rule states)
    python fm27/tuning/reliability.py --build    -> also, if adopted: preds/hybrid_test_rel.jsonl, submissions/v9_main
"""
import argparse, collections, contextlib, io, itertools, json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
import morph_compose as mc
import splithalf as SH
from lexicon import Lexicon, gloss_words, key, trans_words
from glossing import evaluate_glosses

GRID = list(itertools.product([1, 2, 3], [0, 0.5, 0.75, 1], [False, True], [False, True], [False, True]))
T0 = (1, 0, False, False, False)
NAMES = ("n_min", "s_min", "req_ref", "ctx", "draft_agree")
_mer = {}


def mer(p, g):
    if (p, g) not in _mer:
        _mer[(p, g)] = evaluate_glosses(predicted_glosses=[p], gold_glosses=[g])["morphemes"]["error_rate"]
    return _mer[(p, g)]


def route(theta, lex, words, cg, lg, dg):
    """lex: key -> Counter(gloss -> count) of the references. Returns the hybrid line."""
    n_min, s_min, req_ref, ctx, draft_agree = theta
    c, l, d = gloss_words(cg), gloss_words(lg), gloss_words(dg)
    if not (len(c) == len(l) == len(words)):
        return lg
    if len(d) != len(words):
        d = [None] * len(words)
    out = []
    for w, a, b, x in zip(words, c, l, d):
        G = lex.get(key(w))
        n = sum(G.values()) if G else 0
        if n == 0:
            out.append(b); continue
        if a == b:
            out.append(a); continue
        s = max(G.values()) / n
        if ctx and s < 1 and b in G:
            out.append(b); continue
        reliable = n >= n_min and s >= s_min and (a in G or not req_ref)
        out.append(a if reliable or (draft_agree and a == x) else b)
    return " ".join(out)


def splithalf_scores(core, llm, draft, dev):
    """theta -> {(lang, scheme): mean MER}."""
    items = []                                   # (lang, scheme, lex, words, cg, lg, dg, gold)
    for seed, fold, lang, A, B in SH.splits():
        if lang not in ("ami", "tsu"):
            continue
        lex = Lexicon().add(A).d[lang]
        scheme = "blocked" if seed == "blocked" else "random"
        for r in B:
            k3 = (seed, fold, r["id"])
            if k3 not in core or k3 not in llm:
                continue
            items.append((lang, scheme, lex, trans_words(r["transcription"]), core[k3], llm[k3],
                          draft.get(r["id"], {}).get("glosses", ""), r["glosses"]))
    res = {}
    for th in GRID:
        acc = collections.defaultdict(list)
        for lang, scheme, lex, words, cg, lg, dg, gold in items:
            acc[(lang, scheme)].append(mer(route(th, lex, words, cg, lg, dg), gold))
        res[th] = {k: sum(v) / len(v) for k, v in acc.items()}
    return res


def episode_scores(thetas, draft):
    """Two-reference episodes with the C1 LLM outputs: theta -> {lang: mean MER} (Amis, Tsou)."""
    import episodes as E
    train = mc.load(ROOT / "data/train.jsonl")
    llm = {(x["episode"], x["id"]): x["glosses"] for x in E.load(ROOT / "preds/episodes_llm_C1.jsonl")}
    acc = {th: collections.defaultdict(list) for th in thetas}
    for ep, lang, A, B in E.episodes():
        if lang not in ("ami", "tsu"):
            continue
        cfg = mc.lang_cfg(lang, "v7")
        st = mc.LangState(lang, train, A, {k: v for k, v in draft.items() if k in {x["id"] for x in A}}, cfg)
        lex = Lexicon().add(A).d[lang]
        for r in B:
            g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, {}, collections.defaultdict(int), None)
            g = g if gloss_words(g) else "???"
            words = trans_words(r["transcription"])
            for th in thetas:
                acc[th][lang].append(mer(route(th, lex, words, g, llm[(ep, r["id"])], draft.get(r["id"], {}).get("glosses", "")),
                                         r["glosses"]))
    return {th: {l: sum(v) / len(v) for l, v in d.items()} for th, d in acc.items()}


def argmin(scores, f):
    best = min(f(scores[th]) for th in GRID)
    tied = [th for th in GRID if abs(f(scores[th]) - best) < 1e-12]
    return T0 if T0 in tied else tied[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); a = ap.parse_args()
    dev = {r["id"]: r for r in SH.load(ROOT / "data/dev.jsonl")}
    core = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in SH.load(ROOT / "preds/splithalf_core.jsonl")}
    llm = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in SH.load(ROOT / "preds/splithalf_llm_generic_auto.jsonl")}
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    S = splithalf_scores(core, llm, draft, dev)

    # sanity: theta0 reproduces the stored hybrid (results/hybrid_splithalf.json, minc 1)
    ref = json.load(open(ROOT / "results/hybrid_splithalf.json"))["minc1"]
    for lang in ("ami", "tsu"):
        for scheme in ("random", "blocked"):
            assert abs(S[T0][(lang, scheme)] - ref[lang][f"hybrid_{scheme}"]) < 6e-5, (lang, scheme, S[T0][(lang, scheme)])
    print("sanity: theta0 reproduces results/hybrid_splithalf.json", flush=True)

    obj = lambda lang: (lambda d: (d[(lang, "random")] + d[(lang, "blocked")]) / 2)
    pooled = lambda d: sum(d.values()) / len(d)
    tA, tT, tS = argmin(S, obj("ami")), argmin(S, obj("tsu")), argmin(S, pooled)
    held = {"theta_A_on_tsu": obj("tsu")(S[tA]), "theta_T_on_ami": obj("ami")(S[tT]),
            "theta0_tsu": obj("tsu")(S[T0]), "theta0_ami": obj("ami")(S[T0])}
    ca = (held["theta_A_on_tsu"] <= held["theta0_tsu"] + 1e-12 and held["theta_T_on_ami"] <= held["theta0_ami"] + 1e-12
          and (held["theta_A_on_tsu"] < held["theta0_tsu"] - 1e-12 or held["theta_T_on_ami"] < held["theta0_ami"] - 1e-12))
    cb = (all(S[tS][c] <= S[T0][c] + 1e-12 for c in S[T0]) and pooled(S[tS]) < pooled(S[T0]) - 1e-12)
    ep = episode_scores(sorted({T0, tS}), draft)
    cc = all(ep[tS][l] <= ep[T0][l] + 1e-12 for l in ("ami", "tsu"))
    fmt = lambda th: dict(zip(NAMES, th))
    cells = lambda th: {f"{l}_{s}": round(S[th][(l, s)], 4) for (l, s) in sorted(S[th])}
    out = {"theta0": fmt(T0), "theta_A": fmt(tA), "theta_T": fmt(tT), "theta_star": fmt(tS),
           "cells": {"theta0": cells(T0), "theta_A": cells(tA), "theta_T": cells(tT), "theta_star": cells(tS)},
           "held_out": {k: round(v, 4) for k, v in held.items()},
           "episodes_C1": {"theta0": {l: round(v, 4) for l, v in ep[T0].items()}, "theta_star": {l: round(v, 4) for l, v in ep[tS].items()}},
           "condition_a_cross_language": ca, "condition_b_pooled_cells": cb, "condition_c_episodes": cc,
           "adopt": bool(ca and cb and cc),
           "grid": [{**fmt(th), **{f"{l}_{s}": round(v, 4) for (l, s), v in sorted(S[th].items())}} for th in GRID]}
    json.dump(out, open(ROOT / "results/reliability.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "grid"}, indent=1))

    if a.build and out["adopt"]:
        build_test(tS)


def build_test(theta):
    langs = ["ami", "tsu", "eve", "ckb"]
    devrows = [r for r in mc.load(ROOT / "data/dev.jsonl") if r["lang"] in langs]
    test = [r for r in mc.load(ROOT / "data/test.jsonl") if r["lang"] in langs]
    core = {(x["lang"], x["id"]): x["glosses"] for x in SH.load(ROOT / "preds/v7_main_core_core_test.jsonl")}
    llm = {(x["lang"], x["id"]): x for x in SH.load(ROOT / "preds/llm_test_c1_b4.jsonl")}
    draft = mc.read_preds(ROOT / "preds/pg_zs_b4_test.jsonl")
    lex = {l: Lexicon().add([r for r in devrows if r["lang"] == l]).d[l] for l in langs}
    changed = collections.Counter()
    base = {(x["lang"], x["id"]): x["glosses"] for x in SH.load(ROOT / "preds/hybrid_test_c1.jsonl")}
    for r in test:                       # sanity: theta0 reproduces the v8_main hybrid line for line
        k = (r["lang"], r["id"])
        assert route(T0, lex[r["lang"]], trans_words(r["transcription"]), core[k], llm[k]["glosses"], "") == base[k], k
    with open(ROOT / "preds/hybrid_test_rel.jsonl", "w", encoding="utf-8") as f:
        for r in test:
            k = (r["lang"], r["id"])
            h = route(theta, lex[r["lang"]], trans_words(r["transcription"]), core[k], llm[k]["glosses"],
                      draft.get(r["id"], {}).get("glosses", ""))
            changed[r["lang"]] += h != base[k]
            f.write(json.dumps({"id": r["id"], "lang": r["lang"], "glosses": h}, ensure_ascii=False) + "\n")
    print("test sentences whose hybrid line changes vs v8_main:", dict(changed), flush=True)
    import os
    env = dict(os.environ, FM27_DEV_DRAFT=str(ROOT / "preds/pg_zs_dev.jsonl"))
    subprocess.run(["bash", str(ROOT / "fm27/build_submission.sh"), "v9_main", "preds/pg_zs_b4_test.jsonl",
                    "preds/hybrid_test_rel.jsonl", "v7", ",".join(langs)], cwd=ROOT, check=True, env=env)


if __name__ == "__main__":
    main()
