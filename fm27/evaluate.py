"""Score predictions with the official `glossing` scorer, per language and per track.

Predictions file: JSONL with {"id", "glosses"} (extra keys ignored) or a filled ST2027 CSV.

  python fm27/evaluate.py preds/lookup_dev.jsonl            # against data/dev.jsonl
  python fm27/evaluate.py preds.jsonl --gold data/dev.jsonl --by translation
"""

import argparse
import csv
import json
import pathlib
from collections import defaultdict

from glossing import evaluate_glosses

ROOT = pathlib.Path(__file__).resolve().parent.parent
TRACK = {"git": "existing", "ain": "existing", "lez": "existing", "ntu": "existing", "nyb": "existing",
         "ami": "new", "eve": "new", "jya": "new", "ckb": "new", "tsu": "new"}


def load(path):
    path = pathlib.Path(path)
    if path.suffix == ".csv":
        return list(csv.DictReader(open(path, encoding="utf-8")))
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def safe(g: str) -> str:
    # The official scorer returns len(gold) (un-normalised!) for an empty prediction, and its BLEU
    # crashes when a whole group is empty. Punctuation-only strings count as empty after its filtering.
    from glossing.igt import gloss_string_to_word_glosses
    return g if g and gloss_string_to_word_glosses(g) else "???"


def score(pred_rows, gold_rows):
    p = [safe(r["glosses"]) for r in pred_rows]
    g = [r["glosses"] for r in gold_rows]
    m = evaluate_glosses(predicted_glosses=p, gold_glosses=g)
    return {"MER": m["morphemes"]["error_rate"], "morph_acc": m["morphemes"]["accuracy"]["micro"],
            "word_acc": m["words"]["accuracy"]["micro"],
            "stem_f1": m["morphemes"]["classes"]["stem"]["f1"], "gram_f1": m["morphemes"]["classes"]["gram"]["f1"],
            "n": len(g)}


def report(preds, gold, by="lang", quiet=False):
    pred_by_id = {r["id"]: r for r in preds}
    groups = defaultdict(lambda: ([], []))
    missing = 0
    for g in gold:
        if not g.get("glosses"):
            continue
        p = pred_by_id.get(g["id"])
        if p is None:
            missing += 1
            p = {"glosses": ""}
        key = g.get("lang") if by == "lang" else ("with_trans" if g.get("translation") else "no_trans")
        if by == "translation":
            key = f'{g.get("lang")}:{key}'
        groups[key][0].append(p)
        groups[key][1].append(g)
    results = {k: score(*v) for k, v in sorted(groups.items())}
    if by == "lang":
        for track in ("existing", "new"):
            langs = [k for k in results if TRACK.get(k) == track]
            if langs:
                results[f"AVG_{track}"] = {m: sum(results[l][m] for l in langs) / len(langs)
                                           for m in ("MER", "morph_acc", "word_acc")} | {"n": len(langs)}
    if not quiet:
        if missing:
            print(f"WARNING: {missing} gold rows had no prediction")
        print(f'{"group":22s} {"MER":>6s} {"m_acc":>6s} {"w_acc":>6s} {"stemF1":>6s} {"gramF1":>6s} {"n":>5s}')
        for k, v in results.items():
            print(f'{k:22s} {v["MER"]:6.3f} {v["morph_acc"]:6.3f} {v["word_acc"]:6.3f} '
                  f'{v.get("stem_f1", float("nan")):6.3f} {v.get("gram_f1", float("nan")):6.3f} {v["n"]:5d}')
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    ap.add_argument("--gold", default=str(ROOT / "data/dev.jsonl"))
    ap.add_argument("--by", default="lang", choices=["lang", "translation"])
    a = ap.parse_args()
    report(load(a.preds), load(a.gold), a.by)
