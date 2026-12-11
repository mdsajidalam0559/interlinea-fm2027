"""Honest per-language selection of Core settings from results/tuning_grid.jsonl (fm27/tuning/grid.py).

Rule, fixed on 2 Dec 2026 before any grid result was seen:
  For each of git, ain, lez, ntu, nyb, jya, the main-run setting switches from the uniform one
  (s0.9_keep_tall_draft_if_cand) to the setting with the lowest leave-one-out dev MER on the whole development set
  only if BOTH hold:
    (1) cross-fitted selection beats the uniform setting: choosing on one half of the development sentences and
        scoring on the other, averaged over 20 random 2-fold splits (seeds 0-19) and the blocked split (first vs
        second half), gives a lower MER than the uniform setting on the same held-out halves; and
    (2) on the whole development set the chosen setting is better than the uniform one in a paired bootstrap over
        sentences (10,000 resamples), two-sided p < .05.
  Otherwise the language keeps the uniform setting. Ties in selection go to the uniform setting.

    python fm27/tuning/select_settings.py      -> results/tuning_selection.json
"""
import collections, json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
UNIFORM = "s0.9_keep_tall_draft_if_cand"
B = 10000


def main():
    global DEV_ORDER
    DEV_ORDER = [json.loads(l)["id"] for l in open(ROOT / "data/dev.jsonl")]
    S = collections.defaultdict(lambda: collections.defaultdict(dict))
    for f in ["results/tuning_grid.jsonl", "results/tuning_grid2.jsonl"]:   # second grid: see grid.py
        if (ROOT / f).exists():
            for l in open(ROOT / f):
                r = json.loads(l)
                S[r["lang"]][r["cfg"]][r["id"]] = r["mer"]
    if not S:
        raise SystemExit("no grid records: run fm27/tuning/grid.py and fm27/tuning/grid.py 2 first "
                         "(results/tuning_grid.jsonl, results/tuning_grid2.jsonl)")
    out = {}
    for lang, cfgs in S.items():
        ids = [i for i in DEV_ORDER if i in cfgs[UNIFORM]]                # development-file (story) order
        names = sorted(cfgs, key=lambda c: (c != UNIFORM, c))          # uniform first: wins ties
        M = np.array([[cfgs[c][i] for i in ids] for c in names])        # configs x sentences
        n = len(ids)
        splits = []
        for seed in range(20):
            perm = np.random.default_rng(seed).permutation(n)
            splits += [(perm[: n // 2], perm[n // 2:]), (perm[n // 2:], perm[: n // 2])]
        order = np.arange(n)                                              # first vs second half of the file
        splits += [(order[: n // 2], order[n // 2:]), (order[n // 2:], order[: n // 2])]
        sel, uni = [], []
        for a, b in splits:
            k = int(np.argmin(M[:, a].mean(1)))
            sel.append(M[k, b].mean()); uni.append(M[0, b].mean())
        cross_gain = float(np.mean(sel) - np.mean(uni))
        k_all = int(np.argmin(M.mean(1)))
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, size=(B, n))
        d = M[k_all][idx].mean(1) - M[0][idx].mean(1)
        p = min(1.0, 2 * min((np.sum(d >= 0) + 1) / (B + 1), (np.sum(d <= 0) + 1) / (B + 1))) if k_all else 1.0
        switch = bool(k_all and cross_gain < 0 and p < .05)
        out[lang] = {"n": n, "uniform": round(float(M[0].mean()), 4), "best_cfg": names[k_all],
                     "best": round(float(M[k_all].mean()), 4), "cross_fitted_gain": round(cross_gain, 4),
                     "p_best_vs_uniform": round(p, 4), "switch": switch,
                     "chosen": names[k_all] if switch else UNIFORM,
                     "chosen_mer": round(float(M[k_all].mean() if switch else M[0].mean()), 4),
                     "top5": [(names[i], round(float(M[i].mean()), 4)) for i in np.argsort(M.mean(1))[:5]]}
        print(lang, {k: v for k, v in out[lang].items() if k != "top5"})
    json.dump(out, open(ROOT / "results/tuning_selection.json", "w"), indent=1)


if __name__ == "__main__":
    main()
