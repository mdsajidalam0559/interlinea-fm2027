"""Write the three dev prediction sets compared in the paper, plus per-sentence MER.

  python fm27/analysis/make_preds.py
-> paper/analysis_extra/preds_{pg,compose,best}_dev.jsonl, paper/analysis_extra/sentence_mer.csv
"""
import csv
import io
import contextlib

from common import LANGS, OUT, ROOT, dump, load, sent_mer
import compose
import morph_compose

DRAFT = str(ROOT / "preds/pg_zs_dev.jsonl")


def main():
    dev = load(ROOT / "data/dev.jsonl")
    pg = morph_compose.read_preds(DRAFT)          # top beam, parsed exactly as the pipeline reads it
    dump([{"id": r["id"], "lang": r["lang"], "glosses": pg[r["id"]]["glosses"]} for r in dev], OUT / "preds_pg_dev.jsonl")
    with contextlib.redirect_stdout(io.StringIO()):
        compose.main(["--split", "dev", "--langs", ",".join(LANGS), "--draft", DRAFT, "--min_count", "1",
                      "--min_share", "0.6", "--out", str(OUT / "preds_compose_dev.jsonl")])
        best, _ = morph_compose.run("dev", ",".join(LANGS), DRAFT, "best", quiet=True)
    dump(best, OUT / "preds_best_dev.jsonl")
    P = {k: {r["id"]: r["glosses"] for r in load(OUT / f"preds_{k}_dev.jsonl")} for k in ("pg", "compose", "best")}
    with open(OUT / "sentence_mer.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "lang", "mer_pg", "mer_compose", "mer_best"])
        for r in dev:
            w.writerow([r["id"], r["lang"]] + [f'{sent_mer(P[k].get(r["id"], ""), r["glosses"]):.6f}'
                                               for k in ("pg", "compose", "best")])
    import collections
    agg = collections.defaultdict(list)
    for row in csv.DictReader(open(OUT / "sentence_mer.csv")):
        agg[row["lang"]].append([float(row[c]) for c in ("mer_pg", "mer_compose", "mer_best")])
    for l in LANGS:
        v = agg[l]
        print(l, len(v), *[f"{sum(x[i] for x in v) / len(v):.3f}" for i in range(3)])


if __name__ == "__main__":
    main()
