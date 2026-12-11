"""Selecting among Core-corrected beams (rule: fm27/tuning/BEAMSEL_RULE.md, written before this ran).
    python fm27/tuning/beamsel.py           -> results/beamsel.json (leave-one-language-out; decision (a)-(c))
    python fm27/tuning/beamsel.py --build   -> also, if (a)-(c) hold: test selection, guard (d), and if it holds
                                               preds/pg_zs_b4_test_beamsel.jsonl + submissions/v9_main
"""
import argparse, collections, json, os, pathlib, statistics, subprocess, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
import morph_compose as mc
from lexicon import gloss_words, trans_words
from glossing.eval import _error_rate
from glossing.igt import gloss_string_to_morpheme_glosses as M, IGT
from evaluate import safe

LANGS = ["git", "ain", "lez", "ntu", "nyb"]
LAM = 1.0
NAMES = ["rank2", "rank3", "rank4", "score", "extent", "support", "conflict", "keep_line", "mcount_dev", "consensus"]


def smer(p, g):
    return _error_rate([M(safe(p))], [M(g)])


def n_morph(g):
    return sum(1 for m in M(safe(g)) if m != IGT.SEP_TOKEN)


def core_candidates(st, lang, r, entry, cfg):
    """Core on each beam -> list of dicts (gloss, seg, raw features)."""
    words = trans_words((mc.clean_row(r) if cfg["drop_noise"] else r)["transcription"])
    out = []
    for rank, b in enumerate(entry.get("nbest") or [entry]):
        src = {"glosses": b["glosses"], "segmentation": b.get("segmentation", "")}
        tr = []
        g = mc.predict_row(st, r, src, cfg, {}, collections.defaultdict(int), tr)
        if not gloss_words(g):
            g = "???"
        gw = gloss_words(g)
        keep = int(bool(tr) and tr[0].get("src") == "keep_line")
        sup = con = ext = 0.0
        if not keep and len(gw) == len(words) and words:
            for w, x, t in zip(words, gw, tr):
                hit = st.lex.lookup(lang, w, 10)
                sup += bool(hit) and x in {h for h, _ in hit}
                con += bool(hit) and x != hit[0][0]
                ext += x != t.get("draft")
            sup, con, ext = sup / len(words), con / len(words), ext / len(words)
        out.append({"rank": rank, "gloss": g, "seg": src["segmentation"], "nbest_index": rank,
                    "score": float(b.get("score", 0.0)), "extent": ext, "support": sup, "conflict": con,
                    "keep_line": keep, "nm": n_morph(g), "words": gw, "nw": max(1, len(words))})
    med = statistics.median(c["nm"] for c in out)
    for c in out:
        c["mcount_dev"] = abs(c["nm"] - med) / c["nw"]
        others = [o["words"] for o in out if o is not c]
        agree = 0
        for j, x in enumerate(c["words"]):
            agree += sum(1 for o in others if len(o) == len(c["words"]) and o[j] == x) >= 2
        c["consensus"] = agree / max(1, len(c["words"]))
    return out


def feats(c, c1):
    return [c["rank"] == 1, c["rank"] == 2, c["rank"] == 3, c["score"] - c1["score"], c["extent"] - c1["extent"],
            c["support"] - c1["support"], c["conflict"] - c1["conflict"], c["keep_line"] - c1["keep_line"],
            c["mcount_dev"] - c1["mcount_dev"], c["consensus"] - c1["consensus"]]


def dev_items():
    train, dev = mc.load(ROOT / "data/train.jsonl"), mc.load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    v7 = {x["id"]: x["glosses"] for x in mc.load(ROOT / "preds/v7_dev.jsonl")}
    items = []
    for lang in LANGS:
        cfg = mc.lang_cfg(lang, "v7")
        st = mc.LangState(lang, train, dev, draft, cfg)
        for r in [x for x in dev if x["lang"] == lang]:
            st.hold(r)
            cands = core_candidates(st, lang, r, draft[r["id"]], cfg)
            st.release()
            assert cands[0]["gloss"] == v7[r["id"]], ("candidate 1 != v7_dev", r["id"])
            for c in cands:
                c["mer"] = smer(c["gloss"], r["glosses"])
            items.append({"lang": lang, "id": r["id"], "cands": cands})
        print(lang, sum(1 for i in items if i["lang"] == lang), "sentences", flush=True)
    return items


def train_model(items):
    X, y, w = [], [], []
    per_lang = collections.Counter(i["lang"] for i in items for _ in i["cands"][1:])
    for it in items:
        c1 = it["cands"][0]
        for c in it["cands"][1:]:
            X.append(feats(c, c1)); y.append(c["mer"] - c1["mer"]); w.append(1.0 / per_lang[it["lang"]])
    X, y, w = np.array(X, float), np.array(y, float), np.array(w, float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    P = LAM * np.eye(Z.shape[1]); P[0, 0] = 0.0
    W = np.diag(w)
    beta = np.linalg.solve(Z.T @ W @ Z + P, Z.T @ W @ y)
    return {"mu": mu, "sd": sd, "beta": beta}


def select(model, it):
    c1 = it["cands"][0]
    best, bd = 0, 0.0
    for k, c in enumerate(it["cands"][1:], 1):
        z = np.concatenate([[1.0], (np.array(feats(c, c1), float) - model["mu"]) / model["sd"]])
        d = float(z @ model["beta"])
        if d < bd - 1e-12:
            best, bd = k, d
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); a = ap.parse_args()
    items = dev_items()
    mean = lambda v: sum(v) / len(v)
    res = {}
    for lang in LANGS:
        tr = [i for i in items if i["lang"] != lang]
        te = [i for i in items if i["lang"] == lang]
        m = train_model(tr)
        picks = [select(m, i) for i in te]
        res[lang] = {"n": len(te), "v7": mean([i["cands"][0]["mer"] for i in te]),
                     "selector": mean([i["cands"][k]["mer"] for i, k in zip(te, picks)]),
                     "oracle": mean([min(c["mer"] for c in i["cands"]) for i in te]),
                     "changed_share": sum(k != 0 for k in picks) / len(te),
                     "beam_changed": sum(k != 0 for k in picks),
                     "gloss_changed": sum(i["cands"][k]["gloss"] != i["cands"][0]["gloss"] for i, k in zip(te, picks)),
                     "mer_lower": sum(i["cands"][k]["mer"] < i["cands"][0]["mer"] for i, k in zip(te, picks)),
                     "mer_higher": sum(i["cands"][k]["mer"] > i["cands"][0]["mer"] for i, k in zip(te, picks))}
    mac = lambda key, L=LANGS: mean([res[l][key] for l in L])
    no_ain = [l for l in LANGS if l != "ain"]
    ca = mac("selector") <= mac("v7") - 0.005 + 1e-12
    cb = all(res[l]["selector"] <= res[l]["v7"] + 0.003 + 1e-12 for l in LANGS)
    cc = mac("selector", no_ain) <= mac("v7", no_ain) + 1e-12
    full = train_model(items)
    out = {"per_language": {l: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()} for l, d in res.items()},
           "macro": {"v7": round(mac("v7"), 4), "selector": round(mac("selector"), 4), "oracle": round(mac("oracle"), 4)},
           "macro_without_ain": {"v7": round(mac("v7", no_ain), 4), "selector": round(mac("selector", no_ain), 4)},
           "condition_a_macro": ca, "condition_b_no_language_worse": cb, "condition_c_without_ain": cc,
           "adopt_dev": bool(ca and cb and cc),
           "coefficients_all_languages": dict(zip(["intercept"] + NAMES, [round(float(x), 4) for x in full["beta"]]))}
    json.dump(out, open(ROOT / "results/beamsel.json", "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)
    if a.build and out["adopt_dev"]:
        build_test(full, res, out)


def build_test(model, dev_res, out):
    train, dev = mc.load(ROOT / "data/train.jsonl"), mc.load(ROOT / "data/dev.jsonl")
    test = mc.load(ROOT / "data/test.jsonl")
    draft_dev = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    draft = mc.read_preds(ROOT / "preds/pg_zs_b4_test.jsonl")
    base = {x["id"]: x["glosses"] for x in mc.load(ROOT / "preds/v8_main_core_test.jsonl")} \
        if (ROOT / "preds/v8_main_core_test.jsonl").exists() else None
    chosen, share = {}, {}
    for lang in LANGS:
        cfg = mc.lang_cfg(lang, "v7")
        st = mc.LangState(lang, train, dev, draft_dev, cfg)
        rows = [x for x in test if x["lang"] == lang]
        n = 0
        for r in rows:
            cands = core_candidates(st, lang, r, draft[r["id"]], cfg)
            if base is not None:
                assert cands[0]["gloss"] == base[r["id"]], ("candidate 1 != v8_main core test", r["id"])
            k = select(model, {"cands": cands})
            chosen[r["id"]] = k
            n += k != 0
        share[lang] = n / len(rows)
    guard = {l: share[l] <= 2 * dev_res[l]["changed_share"] + 1e-12 for l in LANGS}
    out["test_changed_share"] = {l: round(v, 4) for l, v in share.items()}
    out["condition_d_test_guard"] = guard
    out["adopt"] = bool(out["adopt_dev"] and all(guard.values()))
    json.dump(out, open(ROOT / "results/beamsel.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("test_changed_share", "condition_d_test_guard", "adopt")}, indent=1), flush=True)
    if not out["adopt"]:
        return
    src = [json.loads(l) for l in open(ROOT / "preds/pg_zs_b4_test.jsonl", encoding="utf-8")]
    with open(ROOT / "preds/pg_zs_b4_test_beamsel.jsonl", "w", encoding="utf-8") as f:
        for x in src:
            k = chosen.get(x["id"], 0)
            if k:
                nb = x["nbest"]
                x["nbest"] = [nb[k]] + nb[:k] + nb[k + 1:]
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    env = dict(os.environ, FM27_DEV_DRAFT=str(ROOT / "preds/pg_zs_dev.jsonl"))
    subprocess.run(["bash", str(ROOT / "fm27/build_submission.sh"), "v9_main", "preds/pg_zs_b4_test_beamsel.jsonl",
                    "preds/hybrid_test_c1.jsonl", "v7", "ami,tsu,eve,ckb"], cwd=ROOT, check=True, env=env)


if __name__ == "__main__":
    main()
