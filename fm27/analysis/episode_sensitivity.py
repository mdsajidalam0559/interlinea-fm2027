"""Sensitivity of the candidate-analyses gain (C1 vs C0) on the two-reference Amis episodes (second review, A2).
Per-episode differences, per-sentence contribution, and a diagnostic bootstrap over the distinct target sentences
(each sentence's C1-C0 difference averaged over the episodes it is a target in, then the sentences resampled).
    python fm27/analysis/episode_sensitivity.py  -> results/episode_sensitivity.json
"""
import collections, json, pathlib, random, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
import episodes as E
import morph_compose as mc
from lexicon import gloss_words


def main(lang="ami", B=10000):
    train = mc.load(ROOT / "data/train.jsonl")
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    llm = {c: {(x["episode"], x["id"]): x["glosses"] for x in E.load(ROOT / f"preds/episodes_llm_{c}.jsonl")}
           for c in ("C0", "C1")}
    rows = []                                           # (episode, id, hyb0, hyb1, llm0, llm1)
    for ep, lg, A, Bs in E.episodes():
        if lg != lang:
            continue
        cfg = mc.lang_cfg(lg, "v7")
        st = mc.LangState(lg, train, A, {k: v for k, v in draft.items() if k in {x["id"] for x in A}}, cfg)
        for r in Bs:
            g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, {}, collections.defaultdict(int), None)
            g = g if gloss_words(g) else "???"
            l0, l1 = llm["C0"][(ep, r["id"])], llm["C1"][(ep, r["id"])]
            rows.append((ep, r["id"], E.smer(E.hybrid(lg, A, r, g, l0), r["glosses"]),
                         E.smer(E.hybrid(lg, A, r, g, l1), r["glosses"]), E.smer(l0, r["glosses"]), E.smer(l1, r["glosses"])))
    mean = lambda v: sum(v) / len(v)
    per_ep = {}
    for ep in dict.fromkeys(x[0] for x in rows):
        R = [x for x in rows if x[0] == ep]
        per_ep[ep] = {"n": len(R), "hybrid_C0": round(mean([x[2] for x in R]), 4), "hybrid_C1": round(mean([x[3] for x in R]), 4),
                      "llm_C0": round(mean([x[4] for x in R]), 4), "llm_C1": round(mean([x[5] for x in R]), 4)}
    total = sum(x[3] - x[2] for x in rows)              # net change of summed per-sentence MER (negative = better)
    by_sent = collections.defaultdict(list)
    for x in rows:
        by_sent[x[1]].append(x[3] - x[2])
    contrib = {s: round(sum(v) / total, 3) for s, v in sorted(by_sent.items())}
    d = [mean(v) for v in by_sent.values()]
    rng = random.Random(0)
    boots = sorted(mean([rng.choice(d) for _ in d]) for _ in range(B))
    out = {"lang": lang, "targets": len(rows), "distinct_sentences": len(d),
           "all": {"hybrid_C0": round(mean([x[2] for x in rows]), 4), "hybrid_C1": round(mean([x[3] for x in rows]), 4),
                   "llm_C0": round(mean([x[4] for x in rows]), 4), "llm_C1": round(mean([x[5] for x in rows]), 4)},
           "per_episode": per_ep,
           "episodes_hybrid_better": sum(v["hybrid_C1"] < v["hybrid_C0"] for v in per_ep.values()),
           "episodes_hybrid_worse": sum(v["hybrid_C1"] > v["hybrid_C0"] for v in per_ep.values()),
           "share_of_net_hybrid_gain_by_sentence": contrib,
           "bootstrap_sentence_mean_diff": round(mean(d), 4),
           "bootstrap_95ci": [round(boots[int(0.025 * B)], 4), round(boots[int(0.975 * B) - 1], 4)]}
    json.dump(out, open(ROOT / "results/episode_sensitivity.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
