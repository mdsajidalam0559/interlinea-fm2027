"""No-GPU floor: per-language word-form -> most frequent (segmentation, gloss) lookup.

Unseen words: copy the analysis of the training word with the longest shared suffix/prefix
(cheap morphological analogy); otherwise emit '???'. Also writes submission CSVs for test.

  python fm27/baseline_lookup.py
"""

import csv
import json
import pathlib
import re
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUNCT = re.compile(r"^[^\w]+$")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def words(s):
    return s.split()


def build_lexicon(rows):
    lex = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        t, g = words(r["transcription"]), words(r["glosses"])
        # only trust rows where words align 1:1 after dropping punctuation tokens
        t = [w for w in t if not PUNCT.match(w)]
        g = [w for w in g if not PUNCT.match(w)]
        if len(t) != len(g):
            continue
        for w, gl in zip(t, g):
            lex[r["lang"]][w.lower()][gl] += 1
    return {l: {w: c.most_common(1)[0][0] for w, c in d.items()} for l, d in lex.items()}


def analogise(word, lex):
    best, best_len = None, 0
    for k, g in lex.items():
        # shared suffix favours grammatical endings in suffixing languages
        n = 0
        while n < min(len(k), len(word)) and k[-1 - n] == word[-1 - n]:
            n += 1
        if n > best_len and n >= 3:
            best, best_len = g, n
    if best is None:
        return "???"
    # keep the grammatical tail (uppercase morphemes) of the analogue, unknown stem
    parts = re.split(r"([-=])", best)
    return "".join(p if (p in "-=" or p.isupper() or i > 0) else "???" for i, p in enumerate(parts))


def predict(rows, lexicons):
    out = []
    for r in rows:
        lex = lexicons.get(r["lang"], {})
        pred = []
        for w in words(r["transcription"]):
            if PUNCT.match(w):
                pred.append(w)
                continue
            pred.append(lex.get(w.lower()) or analogise(w.lower(), lex))
        out.append({"id": r["id"], "lang": r["lang"], "glosses": " ".join(pred) or "???"})
    return out


def write_submission(test_rows, preds, track):
    pid = {p["id"]: p["glosses"] for p in preds}
    src = ROOT / f"external/ST2027/data/phase_3/{track}_set/{track}_set_test.csv"
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    out = ROOT / f"submissions/lookup_{track}_set.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            r["glosses"] = pid[r["id"]]
            w.writerow(r)
    print("wrote", out)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "fm27"))
    from evaluate import report

    train, dev, test = (load(ROOT / f"data/{s}.jsonl") for s in ("train", "dev", "test"))
    lex = build_lexicon(train)
    dev_preds = predict(dev, lex)
    (ROOT / "preds").mkdir(exist_ok=True)
    with open(ROOT / "preds/lookup_dev.jsonl", "w", encoding="utf-8") as f:
        for p in dev_preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    report(dev_preds, dev)
    # final: train + dev lexicon for test
    lex_full = build_lexicon(train + dev)
    test_preds = predict(test, lex_full)
    for track in ("existing", "new"):
        write_submission(test, test_preds, track)
