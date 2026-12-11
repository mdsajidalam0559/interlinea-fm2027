"""Shared helpers for fm27/robustness/* (controlled robustness experiments; CPU only, one process, < 500 MB)."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
sys.path.insert(0, str(ROOT / "fm27" / "analysis"))
OUT = ROOT / "paper" / "robustness_extra"
OUT.mkdir(parents=True, exist_ok=True)
DRAFT = str(ROOT / "preds/pg_zs_dev.jsonl")

import numpy as np  # noqa: E402
import morph_compose as mc  # noqa: E402
from common import NAMES, load, sent_mer, norm_tr  # noqa: E402,F401  (fm27/analysis/common.py)

B = 10000


def predict(st, row, src, cfg):
    g = mc.predict_row(st, row, src, cfg)
    return g if mc.gloss_words(g) else "???"


def paired_boot(a, b, rng, n_boot=B):
    """a, b: per-sentence MER arrays of two systems on the same sentences -> bootstrap means (n_boot,) each."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    return a[idx].mean(1), b[idx].mean(1)


def summarise(d):
    """d = bootstrap differences B - A.  -> (ci_lo, ci_hi, two-sided p with add-one smoothing); as significance.py."""
    lo, hi = np.percentile(d, [2.5, 97.5])
    n = len(d)
    p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (n + 1), (np.sum(d >= 0) + 1) / (n + 1)))
    return float(lo), float(hi), float(p)


def f3(x):
    return f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}"


def s3(x):
    return ("+" if x >= 0 else "-") + f3(abs(x))
