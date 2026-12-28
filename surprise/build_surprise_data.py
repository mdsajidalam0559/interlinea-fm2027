"""Build surprise/data/{dev,test}.jsonl from the organisers' surprise CSVs (not redistributed here).

    git clone https://github.com/field-matters/ST2027 external/ST2027
    python surprise/build_surprise_data.py external/ST2027/data/surprise

Reads dev_sakha.csv, dev_shughni.csv and surprise_test.csv and writes the unified rows used by
surprise/run_surprise.py and surprise/card_audit.py. Test rows keep empty segmentation and glosses.
"""
import csv, json, sys
from pathlib import Path

LANG = {"Sakha": "sah", "Shughni": "sgh"}
src = Path(sys.argv[1])
out = Path(__file__).resolve().parent / "data"
out.mkdir(exist_ok=True)


def rows(path, split):
    for r in csv.DictReader(open(path, encoding="utf-8")):
        yield {"id": r["id"], "lang": LANG[r["language"]], "language": r["language"], "glottocode": r["glottocode"],
               "track": "surprise", "source": r["source"], "transcription": r["transcription"],
               "segmentation": r["segmentation"] if split == "dev" else "",
               "glosses": r["glosses"] if split == "dev" else "", "translation": r["translation"], "split": split}


for split, files in (("dev", ["dev_sakha.csv", "dev_shughni.csv"]), ("test", ["surprise_test.csv"])):
    with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for name in files:
            for r in rows(src / name, split):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", out / f"{split}.jsonl")
