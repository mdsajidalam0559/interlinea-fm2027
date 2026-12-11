"""Write official submission CSVs (one per track) from one or more prediction JSONLs, with validation.

Later files override earlier ones per id, so you can layer:  base system, then per-language better systems.

  python fm27/make_submission.py --preds preds/pg_ft_test.jsonl preds/compose_test.jsonl --name v1
"""

import argparse
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from evaluate import safe  # noqa: E402
from hygiene import clean as hygiene_clean  # noqa: E402

TEMPLATES = ROOT / "external/ST2027/data/phase_3"   # official blank test CSVs (override with --templates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--langs", default="", help="optional per-file lang filter, e.g. 'all;ami,tsu' aligned with --preds")
    ap.add_argument("--templates", default=str(TEMPLATES), help="dir with existing_set/ and new_set/ blank test CSVs")
    ap.add_argument("--allow_missing", action="store_true", help="write ??? for ids no prediction file covers")
    a = ap.parse_args()
    T = pathlib.Path(a.templates)
    tracks = {t: T / f"{t}_set/{t}_set_test.csv" for t in ("existing", "new")}

    filters = a.langs.split(";") if a.langs else ["all"] * len(a.preds)
    assert len(filters) == len(a.preds), f"--langs has {len(filters)} entries for {len(a.preds)} prediction files"
    pred = {}
    for path, flt in zip(a.preds, filters):     # later files override earlier ones, per id (deliberate layering)
        keep = None if flt == "all" else set(flt.split(","))
        seen = set()
        for l in open(path, encoding="utf-8"):
            if not l.strip():
                continue
            p = json.loads(l)
            assert p["id"] not in seen, f"duplicate id {p['id']} in {path}"
            seen.add(p["id"])
            if keep is None or p.get("lang") in keep:
                if not p.get("segmentation") and p["id"] in pred:   # gloss-only layer (hybrid): keep the
                    p = dict(p, segmentation=pred[p["id"]].get("segmentation", ""))   # segmentation underneath
                pred[p["id"]] = p

    outdir = ROOT / "submissions" / a.name
    outdir.mkdir(parents=True, exist_ok=True)
    for track, src in tracks.items():
        rows = list(csv.DictReader(open(src, encoding="utf-8")))
        fields = list(rows[0].keys())
        missing, fixed = [], 0
        for r in rows:
            p = pred.get(r["id"])
            if p is None:
                missing.append(r["id"])
                r["glosses"] = "???"
                continue
            g = safe(hygiene_clean(" ".join(p["glosses"].split())))
            fixed += g != " ".join(p["glosses"].split())
            r["glosses"] = g
            if p.get("segmentation"):
                r["segmentation"] = " ".join(p["segmentation"].split())
        out = outdir / f"{track}_set_test.csv"
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        # validation: same columns, ids, order; template fields other than glosses/segmentation unchanged; no empty gloss
        back = list(csv.DictReader(open(out, encoding="utf-8")))
        orig = list(csv.DictReader(open(src, encoding="utf-8")))
        assert list(back[0].keys()) == list(orig[0].keys()), "columns changed"
        assert [b["id"] for b in back] == [o["id"] for o in orig], "row order changed"
        assert len({o["id"] for o in orig}) == len(orig), "template ids not unique"
        assert all(b["glosses"].strip() for b in back), "empty gloss"
        assert all(b[k] == o[k] for b, o in zip(back, orig) for k in o if k not in ("glosses", "segmentation")), \
            "template field altered"
        assert not missing or a.allow_missing, f"{len(missing)} ids without prediction, e.g. {missing[:3]}"
        print(f"{out}: {len(back)} rows, missing {len(missing)}, empty->??? {fixed}"
              + (f"  MISSING e.g. {missing[:3]}" if missing else ""))


if __name__ == "__main__":
    main()
