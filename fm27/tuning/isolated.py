"""Isolated re-check of the Ainu setting (rule: fm27/tuning/ISOLATED_RULE.md, written before this ran).
For each split (A, B) of the Ainu development sentences: choose among the 89 settings by leave-one-out on A with
references = training rows + A; gloss B from training rows + A with the chosen and with the uniform setting.
    python fm27/tuning/isolated.py      -> results/tuning_isolated.json
"""
import collections, contextlib, io, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27")); sys.path.insert(0, str(ROOT / "fm27/analysis")); sys.path.insert(0, str(ROOT / "fm27/tuning"))
import morph_compose as mc
from common import sent_mer
import grid
UNIFORM = "s0.9_keep_tall_draft_if_cand"                         # as fm27/tuning/select_settings.py

LANG = "ain"
DRAFT = ROOT / "preds/pg_zs_dev.jsonl"


def predict_from(train, refs, target, cfg_over, draft):
    """Gloss `target` with references = train + refs (no leave-one-out: target is not among refs)."""
    cfg = mc.lang_cfg(LANG, "uniform", cfg_over)
    st = mc.LangState(LANG, train, refs, draft, cfg)
    out = {}
    for r in target:
        g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, {}, collections.defaultdict(int), None)
        out[r["id"]] = g if mc.gloss_words(g) else "???"
    return out


def main():
    train, dev = mc.load(ROOT / "data/train.jsonl"), mc.load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(DRAFT)
    rows = [r for r in dev if r["lang"] == LANG]                      # development-file (story) order, as select_settings.py
    gold = {r["id"]: r["glosses"] for r in rows}
    cfgs = {grid.name(c): c for c in grid.GRID + grid.GRID2}
    names = sorted(cfgs, key=lambda c: (c != UNIFORM, c))             # uniform first: wins ties
    v7 = mc.PRESETS["v7"][LANG]
    v7_name = next(n for n, c in cfgs.items() if all(c.get(k) == v for k, v in v7.items() if k in c) and
                   all(v7.get(k) == v for k, v in c.items() if k in v7))
    n = len(rows)
    splits = []
    for seed in range(20):
        perm = np.random.default_rng(seed).permutation(n)
        splits += [("random", perm[: n // 2], perm[n // 2:]), ("random", perm[n // 2:], perm[: n // 2])]
    order = np.arange(n)
    splits += [("blocked", order[: n // 2], order[n // 2:]), ("blocked", order[n // 2:], order[: n // 2])]
    res = []
    for kind, a, b in splits:
        A, B = [rows[i] for i in a], [rows[i] for i in b]
        scoreA = {}
        for nm in names:
            with contextlib.redirect_stdout(io.StringIO()):
                p, _ = mc.run("dev", [LANG], str(DRAFT), "uniform", overrides=dict(cfgs[nm]), quiet=True, data=(train, A))
            scoreA[nm] = float(np.mean([sent_mer(x["glosses"], gold[x["id"]]) for x in p]))
        chosen = min(names, key=lambda nm: scoreA[nm])                # min() keeps the first (uniform) on ties
        pc = predict_from(train, A, B, dict(cfgs[chosen]), draft)
        pu = predict_from(train, A, B, dict(cfgs[UNIFORM]), draft)
        mc_ = float(np.mean([sent_mer(pc[r["id"]], gold[r["id"]]) for r in B]))
        mu = float(np.mean([sent_mer(pu[r["id"]], gold[r["id"]]) for r in B]))
        res.append({"kind": kind, "chosen": chosen, "mer_chosen_B": round(mc_, 4), "mer_uniform_B": round(mu, 4),
                    "gain": round(mc_ - mu, 4)})
        print(res[-1], flush=True)
    gains = np.array([r["gain"] for r in res])
    blocked = np.array([r["gain"] for r in res if r["kind"] == "blocked"])
    out = {"lang": LANG, "n": n, "splits": len(res), "uniform": UNIFORM, "v7_setting": v7_name,
           "isolated_gain": round(float(gains.mean()), 4), "blocked_gain": round(float(blocked.mean()), 4),
           "share_splits_gain_below_0": round(float((gains < 0).mean()), 3),
           "times_v7_setting_chosen": sum(r["chosen"] == v7_name for r in res),
           "times_uniform_chosen": sum(r["chosen"] == UNIFORM for r in res),
           "decision": "keep v7 Ainu setting" if gains.mean() < 0 else "existing_set main -> v6_main_core",
           "per_split": res}
    print({k: v for k, v in out.items() if k != "per_split"})
    json.dump(out, open(ROOT / "results/tuning_isolated.json", "w"), indent=1)


if __name__ == "__main__":
    main()
