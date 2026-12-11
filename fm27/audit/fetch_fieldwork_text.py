"""Fetch only the text columns of wav2gloss/fieldwork (audio is skipped via HTTP range reads).
Resumable: one small parquet per upstream shard in paper/audit_extra/cache/fieldwork_text/.
  HF_HUB_OFFLINE= python fm27/audit/fetch_fieldwork_text.py
"""
import pathlib, sys
import pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/audit_extra/cache/fieldwork_text"
OUT.mkdir(parents=True, exist_ok=True)
COLS = ["id", "language", "transcription", "surface", "gloss", "translation", "translation_language"]
fs = HfFileSystem()
order = {"validation": 0, "test": 1, "train": 2}
files = sorted(fs.glob("datasets/wav2gloss/fieldwork/data/*.parquet"),
               key=lambda f: (order[f.split("/")[-1].split("-")[0]], f))
for f in files:
    dst = OUT / f.split("/")[-1]
    if dst.exists():
        continue
    with fs.open(f, "rb", block_size=2**20) as fh:
        pf = pq.ParquetFile(fh)
        cols = [c for c in COLS if c in pf.schema_arrow.names]
        t = pf.read(columns=cols)
    tmp = dst.with_suffix(".tmp")
    pq.write_table(t, tmp); tmp.rename(dst)
    print(dst.name, t.num_rows, cols, flush=True)
print("done")
