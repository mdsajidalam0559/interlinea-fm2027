"""Shared helpers for fm27/linguist/* (linguist-facing analyses; CPU only, one process, a few hundred MB).

Nothing here edits existing files or reads test labels.  Outputs go to paper/linguist_extra/.
"""
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
sys.path.insert(0, str(ROOT / "fm27" / "analysis"))
OUT = ROOT / "paper" / "linguist_extra"
OUT.mkdir(parents=True, exist_ok=True)
DRAFT = str(ROOT / "preds/pg_zs_dev.jsonl")

import numpy as np  # noqa: E402
import morph_compose as mc  # noqa: E402
from common import NAMES, load, sent_mer, japhug_seen_ids  # noqa: E402,F401  (fm27/analysis/common.py)
from evaluate import safe  # noqa: E402
from glossing.igt import IGT, gloss_string_to_morpheme_glosses, gloss_string_to_word_glosses  # noqa: E402,F401

KNOWN = ["git", "ain", "lez", "ntu", "nyb", "jya"]     # annotator convention seen by the draft model / in train
UNSEEN = ["ami", "tsu"]                                # convention unseen (eve, ckb: 2 dev sentences, anecdotes only)
TINY = ["eve", "ckb"]
PRESET = "uniform"


def morphs(g):
    """Morpheme glosses of a gloss line as the official scorer sees them (word separators removed)."""
    return [m for m in gloss_string_to_morpheme_glosses(g) if m != IGT.SEP_TOKEN]


def align(pred, gold):
    """Levenshtein alignment of two token lists (same costs as the official scorer's edit distance).
    -> (distance, ops) with ops = list of (kind, pred_tok|None, gold_tok|None), kind in match/sub/del/ins;
    'del' = gold token with no predicted counterpart, 'ins' = extra predicted token.  Ties: diagonal first."""
    n, m = len(pred), len(gold)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        pi = pred[i - 1]
        di, dp = d[i], d[i - 1]
        for j in range(1, m + 1):
            di[j] = min(dp[j] + 1, di[j - 1] + 1, dp[j - 1] + (pi != gold[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (pred[i - 1] != gold[j - 1]):
            ops.append(("match" if pred[i - 1] == gold[j - 1] else "sub", pred[i - 1], gold[j - 1]))
            i, j = i - 1, j - 1
        elif j and d[i][j] == d[i][j - 1] + 1:
            ops.append(("del", None, gold[j - 1]))
            j -= 1
        else:
            ops.append(("ins", pred[i - 1], None))
            i -= 1
    return d[n][m], ops[::-1]


def edits(pred, gold):
    """Unnormalised, unclamped morpheme edit distance between two gloss lines = number of morpheme glosses a
    linguist has to insert, delete or retype to turn `pred` into `gold`."""
    return align(morphs(safe(pred)), morphs(gold))[0]


def boot_ci(x, rng, n_boot=10000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return float(lo), float(hi)


def f3(x):
    if x != x:
        return "--"
    s = f"{x:.3f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def s3(x):
    return ("+" if x >= 0 else "$-$") + f3(abs(x))


def write_csv(path, rows, fields=None):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", path)


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def style():
    """fm27/figures/acl_style.py (loaded by path: fm27/figures/common.py would shadow fm27/analysis/common.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("acl_style", ROOT / "fm27/figures/acl_style.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
