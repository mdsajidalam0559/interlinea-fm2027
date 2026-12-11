"""Does a stricter lexicon gate remove the small-k penalty seen in learning_curve.py for known-convention languages?

  python fm27/analysis/lc_gate_check.py      -> paper/analysis_extra/lc_gate_check.csv
Same protocol and same random subsets as learning_curve.py (train-pool languages, hybrid system), but the lexicon
and the morph transfer need >= 3 observations (min_count=3, t_count=3) instead of 1.
"""
import csv
import random
from collections import defaultdict

from common import OUT, ROOT, load, sent_mer
import morph_compose as mc
from learning_curve import DRAFT, SEEDS_POOL, predict

LANGS, KS = ["lez", "ntu", "nyb"], [5, 10, 20, 50, 100, 200, 500]


def main():
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(DRAFT)
    base = {(r["lang"], int(r["k"])): float(r["mer_mean"]) for r in csv.DictReader(open(OUT / "learning_curve.csv"))
            if r["system"] == "hybrid" and r["eval_set"] == r["lang"]}
    with open(OUT / "lc_gate_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lang", "k", "mer_gate_c1", "mer_gate_c3_mean", "mer_gate_c3_sd", "mer_k0"])
        for lang in LANGS:
            dev_l = [r for r in dev if r["lang"] == lang]
            pool = [t for t in train if t["lang"] == lang and t["source"] == dev_l[0]["source"]]
            cfg = mc.lang_cfg(lang, "best", {"min_count": 3.0, "t_count": 3.0})
            res = defaultdict(list)
            for seed in range(SEEDS_POOL):
                perm = pool[:]
                random.Random(1000 * seed + 7).shuffle(perm)
                for k in [k for k in KS if k < len(pool)]:
                    st = mc.LangState(lang, perm[:k], [], draft, cfg, use_dev=False)
                    v = [sent_mer(predict(st, r, draft.get(r["id"], {"glosses": ""}), cfg), r["glosses"]) for r in dev_l]
                    res[k].append(sum(v) / len(v))
            for k, v in sorted(res.items()):
                m = sum(v) / len(v)
                sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
                w.writerow([lang, k, f"{base[(lang, k)]:.4f}", f"{m:.4f}", f"{sd:.4f}", f"{base[(lang, 0)]:.4f}"])
                f.flush()
                print(lang, k, f"c1 {base[(lang, k)]:.3f}  c3 {m:.3f} ±{sd:.3f}  k0 {base[(lang, 0)]:.3f}", flush=True)


if __name__ == "__main__":
    main()
