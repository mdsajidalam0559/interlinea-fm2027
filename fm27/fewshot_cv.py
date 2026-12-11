"""Few-shot LoRA adaptation of PolyGloss to surprise-language annotator conventions, k-fold CV over dev.

For each fold: train a LoRA adapter on (dev sentences of the target languages not in the fold) [+ optional anchor rows
from other languages to avoid forgetting], predict the held-out fold, merge predictions -> honest CV dev score.

  python fm27/fewshot_cv.py --langs ami,tsu,eve,ckb --folds 2 --out preds/fewshot_cv_dev.jsonl
  python fm27/fewshot_cv.py --langs ami,tsu,eve,ckb --final --out preds/fewshot_test.jsonl   # train on all dev, predict test
"""

import argparse
import json
import pathlib
import random
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PY = sys.executable


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def dump(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def train_and_predict(train_rows, pred_split_file, workdir, a):
    workdir.mkdir(parents=True, exist_ok=True)
    tr = workdir / "train.jsonl"
    dump(train_rows, tr)
    ck = workdir / "adapter"
    cmd = [PY, str(ROOT / "fm27/finetune_polygloss.py"), "--train", str(tr), "--dev", str(pred_split_file),
           "--out", str(ck), "--lora", str(a.rank), "--weights_dtype", "bf16", "--amp", "none", "--grad_ckpt",
           "--epochs", str(a.epochs), "--lr", str(a.lr), "--max_tokens", str(a.max_tokens), "--accum", "1",
           "--caps", "", "--upsample", "", "--translation_dropout", "0", "--eval_every", "100000",
           "--eval_cap_per_lang", "3", "--max_minutes", str(a.max_minutes)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    out = workdir / "pred.jsonl"
    subprocess.run([PY, str(ROOT / "fm27/polygloss_infer.py"), "--data", str(pred_split_file), "--adapter",
                    str(ck / "last"), "--out", str(out), "--beams", "4", "--nbest", "4", "--bs", "4"], check=True)
    return load(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="ami,tsu,eve,ckb")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--final", action="store_true", help="train on all dev of --langs, predict their test rows")
    ap.add_argument("--repeat", type=int, default=8, help="upsampling factor for target dev sentences")
    ap.add_argument("--anchors", type=int, default=150, help="rows per other language (train) mixed in against forgetting")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max_tokens", type=int, default=2500)
    ap.add_argument("--max_minutes", type=float, default=120)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=str(ROOT / "ckpt/fewshot"))
    a = ap.parse_args()

    langs = a.langs.split(",")
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    rng = random.Random(0)
    anchors = []
    by = {}
    for r in train:
        by.setdefault(r["lang"], []).append(r)
    for l, rows in by.items():
        if l in langs or l in {"cent1972", "kurd1259", "nort2641"}:
            continue  # GlossLM rows for target languages use conflicting conventions
        rows = rows[:]
        rng.shuffle(rows)
        anchors += rows[:a.anchors]
    tgt_dev = [r for r in dev if r["lang"] in langs]
    work = pathlib.Path(a.work)

    if a.final:
        test = [r for r in load(ROOT / "data/test.jsonl") if r["lang"] in langs]
        tf = work / "final_test_input.jsonl"
        work.mkdir(parents=True, exist_ok=True)
        dump(test, tf)
        preds = train_and_predict(tgt_dev * a.repeat + anchors, tf, work / "final", a)
        dump(preds, a.out)
        print("wrote", a.out)
        return

    # stratified folds per language (each language split across folds)
    fold_of = {}
    for l in langs:
        rows = [r for r in tgt_dev if r["lang"] == l]
        rng.shuffle(rows)
        for i, r in enumerate(rows):
            fold_of[r["id"]] = i % a.folds
    all_preds = []
    for k in range(a.folds):
        held = [r for r in tgt_dev if fold_of[r["id"]] == k]
        rest = [r for r in tgt_dev if fold_of[r["id"]] != k]
        hf = work / f"fold{k}_held.jsonl"
        work.mkdir(parents=True, exist_ok=True)
        dump(held, hf)
        all_preds += train_and_predict(rest * a.repeat + anchors, hf, work / f"fold{k}", a)
    dump(all_preds, a.out)
    sys.path.insert(0, str(ROOT / "fm27"))
    from evaluate import report
    print("\n== few-shot LoRA, %d-fold CV on dev" % a.folds)
    report(all_preds, tgt_dev)


if __name__ == "__main__":
    main()
