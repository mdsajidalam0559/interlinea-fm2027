"""Test-set scores of the submitted runs and the check of fm27/tuning/TEST_PREDICTIONS.md (fixed before any test score).

Two modes, depending on what the organisers release:
  python fm27/test_scores.py --gold GOLD [GOLD ...]   # test gold (filled ST2027 CSVs or JSONL with id + glosses)
  python fm27/test_scores.py --reported scores.csv     # organiser-reported MER only: columns run,lang,MER
-> results/test_scores.json; prints per-language MER per run and each prediction's outcome.
With gold, MER is the official corpus-level number (fm27/evaluate.py) and the paired bootstrap (10,000 resamples
over test sentences) uses per-sentence MER, whose mean is the official MER.
"""
import argparse, csv, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from evaluate import TRACK, load, report, safe  # noqa: E402

RUNS = ["v9_main", "v8_main", "v7_main", "v6_main_core", "v7_main_core", "v6_contrastive_llm", "v7_contrastive_think"]
# (id, better run, worse run, languages) -- as stated in TEST_PREDICTIONS.md
PREDICTIONS = [
    ("P1", "v7_main", "v6_main_core", ["ain"]),
    ("P2", "v7_main", "v7_main_core", ["ami", "tsu"]),
    ("P3a", "v7_main", "v6_contrastive_llm", ["ami"]),
    ("P3b", "v6_contrastive_llm", "v7_main", ["tsu"]),
    ("P4", "v7_main", "v7_contrastive_think", ["ami", "tsu"]),
    ("P5", "v8_main", "v7_main", ["ami"]),   # added 4 Dec with the main-run change (EVIDENCE_RULE.md)
]
B = 10000


def run_rows(run):
    rows = []
    for t in ("existing_set", "new_set"):
        rows += list(csv.DictReader(open(ROOT / f"submissions/{run}/{t}_test.csv", encoding="utf-8")))
    return rows


def sentence_mer(pred, gold):
    # the official MER is the mean over sentences of this clamped, normalised edit distance
    from glossing.eval import _error_rate
    from glossing.igt import gloss_string_to_morpheme_glosses as m
    return _error_rate([m(safe(pred))], [m(gold)])


def from_gold(paths):
    lang_of = {json.loads(l)["id"]: json.loads(l)["lang"] for l in open(ROOT / "data/test.jsonl", encoding="utf-8")}
    gold = [dict(r, lang=lang_of[r["id"]]) for p in paths for r in load(p) if r.get("glosses") and r["id"] in lang_of]
    print(f"gold rows: {len(gold)}")
    mer, per_sent = {}, {}
    for run in RUNS:
        preds = run_rows(run)
        print(f"\n== {run}")
        mer[run] = {k: v["MER"] for k, v in report(preds, gold).items()}
        by_id = {r["id"]: r["glosses"] for r in preds}
        per_sent[run] = {g["id"]: sentence_mer(by_id.get(g["id"], ""), g["glosses"]) for g in gold}
    ids_of = {l: [g["id"] for g in gold if g["lang"] == l] for l in TRACK}
    return mer, per_sent, ids_of


def check(mer, per_sent=None, ids_of=None):
    out = []
    for pid, better, worse, langs in PREDICTIONS:
        for l in langs:
            if l not in mer.get(better, {}) or l not in mer.get(worse, {}):
                out.append({"id": pid, "lang": l, "outcome": "no score"}); continue
            d = mer[better][l] - mer[worse][l]
            r = {"id": pid, "lang": l, "better": better, "worse": worse, "mer_better": round(mer[better][l], 4),
                 "mer_worse": round(mer[worse][l], 4), "diff": round(d, 4), "confirmed": bool(d < 0)}
            if per_sent:
                ids = ids_of[l]
                a = np.array([per_sent[better][i] for i in ids]); b = np.array([per_sent[worse][i] for i in ids])
                idx = np.random.default_rng(0).integers(0, len(ids), size=(B, len(ids)))
                bd = a[idx].mean(1) - b[idx].mean(1)
                p = min(1.0, 2 * min((np.sum(bd >= 0) + 1) / (B + 1), (np.sum(bd <= 0) + 1) / (B + 1)))
                r |= {"n": len(ids), "p": round(float(p), 4), "significant": bool(d < 0 and p < .05)}
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gold", nargs="+"); g.add_argument("--reported")
    ap.add_argument("--out", default=str(ROOT / "results/test_scores.json"))
    a = ap.parse_args()
    if a.gold:
        mer, per_sent, ids_of = from_gold(a.gold)
        preds = check(mer, per_sent, ids_of)
    else:
        mer = {}
        for r in csv.DictReader(open(a.reported, encoding="utf-8")):
            mer.setdefault(r["run"], {})[r["lang"]] = float(r["MER"])
        preds = check(mer)
    print("\nPredictions (fm27/tuning/TEST_PREDICTIONS.md):")
    for r in preds:
        print(" ", {k: v for k, v in r.items() if k not in ("better", "worse")})
    json.dump({"source": "gold" if a.gold else "reported", "mer": mer, "predictions": preds},
              open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
