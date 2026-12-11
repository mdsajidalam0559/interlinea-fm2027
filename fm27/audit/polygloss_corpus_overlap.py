"""Which ST2027 development and test sentences occur in the PolyGloss corpus (lecslab/polygloss-corpus, gated;
access granted 5 Dec 2026, revision 119dc241). Settles P3: whether the draft model's training data contain them.

Needs external/polygloss-corpus/data/*.parquet (huggingface_hub snapshot of the dataset; the 294 `None_ID...` files
outside the default configuration are not used). ST2027 test rows are read for id, lang and transcription only.
    python fm27/audit/polygloss_corpus_overlap.py   -> results/polygloss_corpus_overlap.json

Matching, permissive (as fm27/audit/newset_overlap.py; any language, word boundaries dropped, so these are
candidates for inspection): accent-insensitive word key; `exact` = same key; `substring` = one key
contains the other (both >= 20 characters; checked against rows of the same glottocode and rows sharing a 5-gram);
`shared_5gram` = at least one word 5-gram in common. Corpus files are grouped as training side (train, pretrain,
train_OOD) and held-out side (dev*, test*, validation_OOD).
Strict (out["strict"]): same glottocode and the same normalised word sequence with word boundaries kept.
"""
import collections, glob, json, pathlib, re, unicodedata
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]


def words(s):  # as fm27/audit/newset_overlap.py (that module runs its audit on import)
    s = unicodedata.normalize("NFD", str(s or "")).lower()
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[-=.~]", "", s)
    return [w for w in (re.sub(r"[^\w]", "", t) for t in s.split()) if w]


def key(ws):
    return "".join(ws)


def grams(ws, n=5):
    return {" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1)}

TRAIN_SIDE = ("train", "pretrain", "train_OOD")


def load_corpus():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "external/polygloss-corpus/data/[a-z]*.parquet"))):
        part = pathlib.Path(f).name.split("-")[0]
        d = pd.read_parquet(f, columns=["id", "source", "transcription", "glottocode"])
        for r in d.itertuples():
            rows.append((part, r.id, r.source, r.glottocode, r.transcription))
    return rows


def main():
    corpus = load_corpus()
    print("corpus rows", len(corpus), collections.Counter(p for p, *_ in corpus), flush=True)
    full = collections.defaultdict(list)
    g5 = collections.defaultdict(set)
    bylang = collections.defaultdict(list)
    keys = {}
    for i, (part, rid, src, gc, t) in enumerate(corpus):
        ws = words(t)
        if not ws:
            continue
        k = key(ws)
        keys[i] = k
        full[k].append(i)
        bylang[gc].append(i)
        for g in grams(ws):
            g5[g].add(i)
    st = {"dev": [json.loads(l) for l in open(ROOT / "data/dev.jsonl", encoding="utf-8")],
          "test": [json.loads(l) for l in open(ROOT / "data/test.jsonl", encoding="utf-8")]}
    official_train = collections.defaultdict(set)   # our training file, official (SIGMORPHON / task) rows
    for l in open(ROOT / "data/train.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if not r.get("source", "").startswith("glosslm"):
            official_train[r["lang"]].add(key(words(r["transcription"])))

    def side(i):
        return "train_side" if corpus[i][0] in TRAIN_SIDE else "held_out_side"

    out = {"revision": "119dc241c6636e5ddee012688e3199c751c98cc0",
           "corpus_rows_by_file": dict(collections.Counter(p for p, *_ in corpus)), "by_split": {}}
    for split, rows in st.items():
        res = {}
        for lang in sorted({r["lang"] for r in rows}):
            R = [r for r in rows if r["lang"] == lang]
            gc = R[0]["glottocode"]
            c = collections.Counter()
            src_train = collections.Counter()
            files_exact = collections.Counter()
            ex = collections.defaultdict(list)
            for r in R:
                ws = words(r["transcription"]); k = key(ws)
                hits = full.get(k, [])
                for s in ("train_side", "held_out_side"):
                    if any(side(i) == s for i in hits):
                        c[f"exact_{s}"] += 1
                for p in {corpus[i][0] for i in hits}:
                    files_exact[p] += 1
                for i in {i for i in hits if side(i) == "train_side"}:
                    src_train[corpus[i][2]] += 1
                tr_hits = [i for i in hits if side(i) == "train_side"]
                if tr_hits:
                    c["exact_train_side_also_in_official_training_file"] += k in official_train[lang]
                    if len(ex["exact_train_side"]) < 5:
                        ex["exact_train_side"].append((r["id"], corpus[tr_hits[0]][0], corpus[tr_hits[0]][1]))
                    continue
                gs = grams(ws)
                cand = {i for g in gs for i in g5.get(g, ())}
                tr5 = {i for i in cand if side(i) == "train_side"}
                if len(k) >= 20:
                    pool = tr5 | {i for i in bylang.get(gc, []) if side(i) == "train_side"}
                    sub = next((i for i in pool if len(keys[i]) >= 20 and (k in keys[i] or keys[i] in k)), None)
                    if sub is not None:
                        c["substring_train_side"] += 1
                        if len(ex["substring_train_side"]) < 5:
                            ex["substring_train_side"].append((r["id"], corpus[sub][0], corpus[sub][1]))
                        continue
                if tr5:
                    c["shared_5gram_only_train_side"] += 1
                    if len(ex["shared_5gram_only_train_side"]) < 5:
                        ex["shared_5gram_only_train_side"].append((r["id"], sorted(corpus[i][1] for i in tr5)[:3]))
            res[lang] = {"n": len(R), **{k2: c.get(k2, 0) for k2 in (
                "exact_train_side", "exact_train_side_also_in_official_training_file", "substring_train_side",
                "shared_5gram_only_train_side", "exact_held_out_side")},
                "exact_by_corpus_file": dict(files_exact), "train_side_exact_sources": dict(src_train),
                "examples": dict(ex)}
            print(split, lang, {k2: v for k2, v in res[lang].items() if k2 not in ("examples",)}, flush=True)
        out["by_split"][split] = res
    # second review of bundle 6, finding 4: strict matches keep word boundaries and require the same glottocode;
    # permissive-only exact matches (other language, or words collapsed together) are listed for inspection
    strict = collections.defaultdict(list)
    for i, (part, rid, src, gc, t) in enumerate(corpus):
        ws = words(t)
        if ws:
            strict[(gc, " ".join(ws))].append(i)
    out["strict"] = {}
    for split, rows in st.items():
        res = {}
        for lang in sorted({r["lang"] for r in rows}):
            R = [r for r in rows if r["lang"] == lang]
            c = collections.Counter()
            cand = []
            for r in R:
                ws = words(r["transcription"])
                hs = [i for i in strict.get((r["glottocode"], " ".join(ws)), []) if side(i) == "train_side"]
                hp = [i for i in full.get(key(ws), []) if side(i) == "train_side"]
                if hs:
                    c["strict_exact_train_side"] += 1
                    c["strict_exact_train_side_also_in_official_training_file"] += key(ws) in official_train[lang]
                    c["strict_exact_train_side_le5_words"] += len(ws) <= 5
                elif hp:
                    c["permissive_only_train_side"] += 1
                    cand.append({"id": r["id"], "transcription": r["transcription"],
                                 "matches": sorted({(corpus[i][1], corpus[i][3]) for i in hp})[:3]})
            res[lang] = {"n": len(R), **{k: c.get(k, 0) for k in (
                "strict_exact_train_side", "strict_exact_train_side_also_in_official_training_file",
                "strict_exact_train_side_le5_words", "permissive_only_train_side")}, "permissive_only_candidates": cand[:10]}
            print("strict", split, lang, {k: v for k, v in res[lang].items() if k != "permissive_only_candidates"}, flush=True)
        out["strict"][split] = res
    json.dump(out, open(ROOT / "results/polygloss_corpus_overlap.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
