"""Do ST2027 Ainu dev/test ids fall in wav2gloss/fieldwork validation/test (PolyGloss held-out) or train?"""
import csv, json, pathlib
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
ROOT = pathlib.Path(__file__).resolve().parent.parent
fs = HfFileSystem(); res = {}
for split in ["validation", "test"]:
    ids = set()
    for f in sorted(fs.glob(f"datasets/wav2gloss/fieldwork/data/{split}-*.parquet")):
        with fs.open(f, "rb", block_size=2**20) as fh:
            d = pq.ParquetFile(fh).read(columns=["id", "language"]).to_pydict()
        ids |= {i for i, l in zip(d["id"], d["language"]) if l == "ainu1240"}
    res[split] = ids; print(split, len(ids), flush=True)
json.dump({k: sorted(v) for k, v in res.items()}, open(ROOT / "external/ainu/fieldwork_eval_ids.json", "w"))
for name, p in [("dev", "external/ST2027/data/phase_1/st_phase_1_dev.csv"), ("test", "external/ST2027/data/phase_3/existing_set/existing_set_test.csv")]:
    s = {r["id"] for r in csv.DictReader(open(ROOT / p)) if r["language"] == "Hokkaido Ainu"}
    print(f"ST2027 {name} {len(s)}: fieldwork validation {len(s & res['validation'])}, fieldwork test {len(s & res['test'])}, neither {len(s - res['validation'] - res['test'])}", flush=True)
