"""Submission CSV for the optional surprise track: the official sakha_test.csv rows followed by the shughni_test.csv rows,
glosses from the hybrid (layered on Core, which carries the draft segmentation), with the hygiene and checks of
fm27/make_submission.py. Writes submissions/surprise_v9_main/surprise_test.csv and the Codabench ZIP.
  python surprise/make_surprise_submission.py surprise/results"""
import csv, json, pathlib, sys, zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from evaluate import safe  # noqa: E402
from hygiene import clean as hygiene_clean  # noqa: E402

res = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "surprise/results")
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
core = {x["id"]: x for x in load(res / "core_test.jsonl")}
hyb = {x["id"]: x for x in load(res / "hybrid_test.jsonl")}
tpl = [ROOT / "surprise/official/sakha_test.csv", ROOT / "surprise/official/shughni_test.csv"]
rows = [r for p in tpl for r in csv.DictReader(open(p, encoding="utf-8"))]
orig = [dict(r) for r in rows]
fields = list(rows[0].keys())
for r in rows:
    g = hyb[r["id"]]["glosses"] if r["id"] in hyb else core[r["id"]]["glosses"]
    r["glosses"] = safe(hygiene_clean(" ".join(g.split())))
    seg = core.get(r["id"], {}).get("segmentation", "")
    if seg:
        r["segmentation"] = " ".join(seg.split())
out = ROOT / "submissions/surprise_v9_main"
out.mkdir(parents=True, exist_ok=True)
csvp = out / "surprise_test.csv"
with open(csvp, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
back = list(csv.DictReader(open(csvp, encoding="utf-8")))
assert list(back[0].keys()) == fields, "columns changed"
assert [b["id"] for b in back] == [o["id"] for o in orig], "row order changed"
assert len({o["id"] for o in orig}) == len(orig), "template ids not unique"
assert all(b["glosses"].strip() for b in back), "empty gloss"
assert all(b[k] == o[k] for b, o in zip(back, orig) for k in o if k not in ("glosses", "segmentation")), "field altered"
assert all(r["id"] in hyb for r in orig), "id without hybrid prediction"
zp = ROOT / "submissions/codabench/surprise/1_surprise_v9_main.zip"
zp.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(csvp, "predictions.csv")
q = sum("???" in b["glosses"] for b in back)
print(f"{csvp}: {len(back)} rows ({sum(b['language'] == 'Sakha' for b in back)} Sakha, "
      f"{sum(b['language'] == 'Shughni' for b in back)} Shughni), rows with ???: {q}; zip: {zp}")
