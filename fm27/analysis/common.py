"""Shared helpers for the paper's extra analyses (fm27/analysis/*).  CPU only; nothing here touches a model."""

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
OUT = ROOT / "paper" / "analysis_extra"
OUT.mkdir(parents=True, exist_ok=True)

from glossing.eval import _error_rate  # noqa: E402  (official scorer's sentence-level routine)
from glossing.igt import gloss_string_to_morpheme_glosses  # noqa: E402
from evaluate import TRACK, safe  # noqa: E402

LANGS = ["git", "ain", "lez", "ntu", "nyb", "ami", "eve", "jya", "ckb", "tsu"]
NAMES = {"git": "Gitksan", "ain": "Ainu", "lez": "Lezgi", "ntu": "Natugu", "nyb": "Nyangbo", "ami": "Amis",
         "eve": "Even", "jya": "Japhug", "ckb": "Mukri Kurdish", "tsu": "Tsou"}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def dump(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sent_mer(pred: str, gold: str) -> float:
    """Official per-sentence MER (normalised morpheme Levenshtein, clamped at 1; empty prediction -> '???')."""
    return _error_rate([gloss_string_to_morpheme_glosses(safe(pred))], [gloss_string_to_morpheme_glosses(gold)])


def mer(preds: dict, gold_rows) -> float:
    """Corpus MER = mean of sentence MERs.  preds: id -> gloss string."""
    v = [sent_mer(preds.get(g["id"], ""), g["glosses"]) for g in gold_rows]
    return sum(v) / len(v)


def norm_tr(s: str) -> str:
    return re.sub(r"[\W_]+", "", s.lower())


def japhug_seen_ids(dev):
    """Japhug dev ids whose transcription (letters/digits only, lower-cased) occurs among the GlossLM corpus rows
    for Japhug (glottocode japh1234; all from imtvault), i.e. in PolyGloss's training data.
    Computed once by streaming the parquet in small batches and cached in paper/analysis_extra/jya_seen_ids.json."""
    cache = OUT / "jya_seen_ids.json"
    if cache.exists():
        return set(json.loads(cache.read_text()))
    import pyarrow.parquet as pq
    s = set()
    pf = pq.ParquetFile(ROOT / "external/glosslm/data/train-00000-of-00001.parquet")
    for b in pf.iter_batches(batch_size=5000, columns=["transcription", "glottocode"]):
        for t, g in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
            if g == "japh1234" and t:
                s.add(norm_tr(t))
    ids = sorted(r["id"] for r in dev if r["lang"] == "jya" and norm_tr(r["transcription"]) in s)
    cache.write_text(json.dumps(ids))
    return set(ids)


def tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("^", r"\^{}"), ("~", r"\~{}"), ("$", r"\$")):
        s = s.replace(a, b)
    return s
