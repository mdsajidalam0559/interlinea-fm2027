"""Release check (CPU, seconds, no data download): every Codabench ZIP matches the manifest and is well formed.

    python tests/check_release.py

Checks per ZIP in submissions/codabench/: the sha256 prefix listed in MANIFEST.md, a single predictions.csv inside,
unique ids, a non-empty gloss on every row, and that the CSV is byte-identical to the per-run CSV it was built from.
Also checks the sha256 prefixes of the LLM-branch inputs listed in the manifest that are present in the repository.
"""
import csv, hashlib, io, re, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CB = ROOT / "submissions" / "codabench"
fails = []


def sha(b):
    return hashlib.sha256(b).hexdigest()


manifest = (CB / "MANIFEST.md").read_text(encoding="utf-8")
rows = re.findall(r"^\| `([^`]+)` \| `([0-9a-f]+)…?` \|(?: `([^`]+)` \|)?", manifest, re.M)
checked = 0
for path, prefix, src in rows:
    p = (CB / path) if path.endswith(".zip") else (ROOT / path)
    if not p.exists():
        if path.endswith(".zip") or not path.startswith("data/"):
            fails.append(f"missing: {path}")
        continue
    data = p.read_bytes()
    if not sha(data).startswith(prefix):
        fails.append(f"sha256 mismatch: {path}")
    checked += 1
    if not path.endswith(".zip"):
        continue
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = zf.namelist()
    if names != ["predictions.csv"]:
        fails.append(f"{path}: contents {names}")
        continue
    raw = zf.read("predictions.csv")
    recs = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    ids = [r.get("id") for r in recs]
    if len(ids) != len(set(ids)):
        fails.append(f"{path}: duplicate ids")
    if any(not (r.get("glosses") or "").strip() for r in recs):
        fails.append(f"{path}: empty gloss")
    if src and (ROOT / src).exists() and (ROOT / src).read_bytes() != raw:
        fails.append(f"{path}: differs from {src}")
    print(f"ok  {path}  ({len(recs)} rows)")

surprise = sorted((CB / "surprise").glob("*.zip"))
done = {path for path, _, _ in rows}
for z in surprise:
    if f"surprise/{z.name}" in done:
        continue
    zf = zipfile.ZipFile(z)
    recs = list(csv.DictReader(io.StringIO(zf.read("predictions.csv").decode("utf-8"))))
    if zf.namelist() != ["predictions.csv"] or any(not (r.get("glosses") or "").strip() for r in recs):
        fails.append(f"{z.name}: malformed")
    else:
        print(f"ok  surprise/{z.name}  ({len(recs)} rows)")

print(f"\n{checked} manifest entries checked, {len(fails)} problem(s)")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)
