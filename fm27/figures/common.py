"""Shared style and helpers for the paper figures (fm27/figures/fig_*.py).

Style follows fm27/analysis/learning_curve.py (serif, 7 pt, thin spines, vector PDF with embedded TrueType).
Palette: three hues that stay apart under protan/deutan simulation and differ in lightness, so the bars also
separate in greyscale; "optimistic" bars are additionally hatched.
"""
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "paper/novelty_extra"
RES, AX, PREDS = ROOT / "results", ROOT / "paper/analysis_extra", ROOT / "preds"

C_PG = "#b8b8b8"     # draft (PolyGloss off the shelf): light grey
C_CORE = "#1f5fa8"   # Core: dark blue (as the hybrid line of the learning curve, slightly darker for fills)
C_LLM = "#eb6834"    # LLM: orange (as the lexicon-only line of the learning curve)
C_LLM_L = "#f6b48f"  # lighter orange
C_INK = "#222222"
FS = 7               # minimum font size at print size

NAMES = {"git": "Gitksan", "ain": "Ainu", "lez": "Lezgi", "ntu": "Natugu", "nyb": "Nyangbo",
         "ami": "Amis", "eve": "Even", "jya": "Japhug", "ckb": "Mukri K.", "tsu": "Tsou"}
EXISTING, NEW = ["git", "ain", "lez", "ntu", "nyb"], ["ami", "tsu", "eve", "ckb", "jya"]


def setup():
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "font.size": FS, "mathtext.fontset": "stix", "axes.linewidth": 0.5, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2, "hatch.linewidth": 0.5, "axes.labelsize": FS,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS})
    return plt


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    print("wrote", OUT / f"{name}.pdf", "and .png")


def read_json(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sentence_mer(pred: str, gold: str) -> float:
    """Per-sentence MER exactly as glossing.eval._error_rate (edit distance / |gold|, clamped at 1); an empty
    prediction is replaced by the placeholder '???' as in fm27/evaluate.safe."""
    from glossing.igt import IGT, gloss_string_to_morpheme_glosses, gloss_string_to_word_glosses
    if not pred or not gloss_string_to_word_glosses(pred):
        pred = "???"
    p = [x for x in gloss_string_to_morpheme_glosses(pred) if x != IGT.SEP_TOKEN]
    g = [x for x in gloss_string_to_morpheme_glosses(gold) if x != IGT.SEP_TOKEN]
    prev = list(range(len(g) + 1))
    for i in range(1, len(p) + 1):
        cur = [i] + [0] * len(g)
        for j in range(1, len(g) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (p[i - 1] != g[j - 1]))
        prev = cur
    return min(prev[-1] / len(g), 1.0)


def boot_ci(x, n_boot=10000, seed=2027):
    """Percentile 95% CI of the mean of per-sentence scores (sentence-level bootstrap)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_track_ci(per_lang, n_boot=10000, seed=2027):
    """CI of the unweighted mean of language MERs; sentences are resampled within each language."""
    rng = np.random.default_rng(seed)
    tot = np.zeros(n_boot)
    for x in per_lang:
        x = np.asarray(x, dtype=float)
        tot += x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    tot /= len(per_lang)
    return float(np.percentile(tot, 2.5)), float(np.percentile(tot, 97.5))


def dev_gold(langs):
    """Gold gloss lines of the development set.  The ONLY input outside results/, paper/analysis_extra/ and preds/:
    needed to turn the LLM prediction files into per-sentence scores for bootstrap intervals."""
    return {r["id"]: r for r in read_jsonl(ROOT / "data/dev.jsonl") if r["lang"] in langs}


sys.path.insert(0, str(ROOT / "fm27"))
