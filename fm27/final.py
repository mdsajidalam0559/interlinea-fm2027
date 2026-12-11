"""Config-driven final pipeline: per-language compose settings -> dev score (LOO) and test predictions -> submission.

  python fm27/final.py --config fm27/configs/v1.json --split dev          # score the config on dev (LOO)
  python fm27/final.py --config fm27/configs/v1.json --split test --name v1  # write submissions/v1/*.csv

Config format: {"draft_dev": "...", "draft_test": "...", "langs": {"git": {"min_count": 1, "min_share": 0.8,
                 "misalign": "keep", "draft_dev": optional override, "types_test": optional, ...}, ...}}
"""

import argparse
import contextlib
import io
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
import compose  # noqa: E402

KEYS = {"min_count": "--min_count", "min_share": "--min_share", "misalign": "--misalign", "train_w": "--train_w"}


def run_lang(lang, cfg, glob_cfg, split, out):
    c = {**{k: v for k, v in glob_cfg.items() if k != "langs"}, **cfg}
    argv = ["--split", split, "--langs", lang, "--draft", c[f"draft_{split}"], "--quiet", "--out", out]
    for k, flag in KEYS.items():
        if k in c:
            argv += [flag, str(c[k])]
    if c.get(f"types_{split}"):
        argv += ["--types", c[f"types_{split}"]]
    if c.get(f"sent_{split}"):
        argv += ["--sent", c[f"sent_{split}"]]
    if c.get("no_lex"):
        argv += ["--no_lex"]
    with contextlib.redirect_stdout(io.StringIO()):
        return compose.main(argv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    tmp = ROOT / "preds" / f"final_{pathlib.Path(a.config).stem}_{a.split}"
    tmp.mkdir(parents=True, exist_ok=True)
    rows, scores = [], {}
    for lang, lc in cfg["langs"].items():
        out = tmp / f"{lang}.jsonl"
        res = run_lang(lang, lc, cfg, a.split, str(out))
        rows += [json.loads(l) for l in open(out, encoding="utf-8")]
        if res:
            scores[lang] = res[lang]["MER"]
    merged = ROOT / "preds" / f"final_{pathlib.Path(a.config).stem}_{a.split}.jsonl"
    with open(merged, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.split == "dev":
        ex = [scores[l] for l in ("git", "ain", "lez", "ntu", "nyb") if l in scores]
        nw = [scores[l] for l in ("ami", "eve", "jya", "ckb", "tsu") if l in scores]
        print(" ".join(f"{l}:{v:.3f}" for l, v in scores.items()))
        if ex:
            print(f"AVG existing {sum(ex) / len(ex):.4f} ({len(ex)} langs)")
        if nw:
            print(f"AVG new      {sum(nw) / len(nw):.4f} ({len(nw)} langs)")
    else:
        print("wrote", merged, len(rows), "rows")
        if a.name:
            subprocess.run([sys.executable, str(ROOT / "fm27/make_submission.py"), "--preds", str(merged), "--name", a.name],
                           check=True)


if __name__ == "__main__":
    main()
