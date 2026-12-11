"""Recompute every number the paper cites that is not produced by another script; write results/*.json.

  python fm27/make_results.py
"""

import json
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from evaluate import report, safe  # noqa: E402
from lexicon import Lexicon, key, trans_words  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
train, dev, test = (load(ROOT / f"data/{s}.jsonl") for s in ("train", "dev", "test"))


def dump(name, obj):
    json.dump(obj, open(OUT / f"{name}.json", "w"), indent=1, ensure_ascii=False)
    print("wrote", name, json.dumps(obj, ensure_ascii=False)[:300])


# 1. dev-lexicon coverage of test tokens and within-test repetition (new_set)
cov = {}
for lang in ["ami", "tsu", "eve", "ckb", "jya"]:
    lex_dev = Lexicon().add([r for r in dev if r["lang"] == lang])
    lex_all = Lexicon().add([r for r in dev + train if r["lang"] == lang])
    toks = [w for r in test if r["lang"] == lang for w in trans_words(r["transcription"])]
    freq = Counter(key(w) for w in toks)
    cov[lang] = {"test_tokens": len(toks), "types": len(freq),
                 "cov_dev_lexicon": round(sum(bool(lex_dev.lookup(lang, w, 1)) for w in toks) / len(toks), 3),
                 "cov_dev_train_lexicon": round(sum(bool(lex_all.lookup(lang, w, 1)) for w in toks) / len(toks), 3),
                 "repeated_form_token_share": round(sum(v for v in freq.values() if v >= 2) / len(toks), 3)}
dump("test_coverage", cov)

# 2. scorer behaviour on empty / punctuation-only predictions (why we never emit empty glosses)
from glossing import evaluate_glosses  # noqa: E402
gold = ["DET cat-PL run-3PL", "1SG go-PST home"]
beh = {}
for name, pred in [("correct", gold), ("one_empty", ["", gold[1]]), ("one_punct_only", [".", gold[1]]),
                   ("one_placeholder", ["???", gold[1]])]:
    try:
        beh[name] = round(evaluate_glosses(predicted_glosses=pred, gold_glosses=gold)["morphemes"]["error_rate"], 3)
    except Exception as e:  # all-empty groups crash the BLEU computation
        beh[name] = f"ERROR {type(e).__name__}"
try:
    evaluate_glosses(predicted_glosses=["", ""], gold_glosses=gold)
    beh["all_empty"] = "ok"
except Exception as e:
    beh["all_empty"] = f"ERROR {type(e).__name__}: {e}"
beh["note"] = "MER is averaged per sentence and clamped at 1 for non-empty predictions; an empty prediction contributes len(gold)"
dump("scorer_behaviour", beh)

# 3. LLM sentence mode vs core system on identical 40-sentence subsets (existing_set + Japhug)
devd = {r["id"]: r for r in dev}
core = {x["id"]: x for x in load(ROOT / "preds/core_best_dev.jsonl")}
sub = {}
for tag, f in [("v1cards", "preds/llm_sent_dev_old_v1cards.jsonl"), ("v2cards_dict", "preds/llm_sent_dev_old_v2cards.jsonl")]:
    if not (ROOT / f).exists():
        continue
    P = load(ROOT / f)
    ids = [p["id"] for p in P]
    g = [devd[i] for i in ids]
    a, b = report(P, g, quiet=True), report([core[i] for i in ids], g, quiet=True)
    sub[tag] = {l: {"llm": round(a[l]["MER"], 3), "core": round(b[l]["MER"], 3), "n": a[l]["n"]}
                for l in ["git", "ain", "lez", "ntu", "nyb", "jya"] if l in a}
dump("llm_vs_core_subsets", sub)

# 4. LLM sentence mode on new languages (LOO references; card condition noted)
llm = {}
for tag, f in [("v1cards_full", "preds/llm_sent_dev_v1cards.jsonl"), ("v2cards_full_dict", "preds/llm_sent_dev_new_v2cards.jsonl"),
               ("generic_cards", "preds/llm_sent_dev_generic.jsonl"), ("no_cards", "preds/llm_sent_dev_nocard.jsonl")]:
    if (ROOT / f).exists():
        P = load(ROOT / f)
        g = [devd[p["id"]] for p in P]
        r = report(P, g, quiet=True)
        llm[tag] = {l: round(r[l]["MER"], 3) for l in ["ami", "tsu", "eve", "ckb"] if l in r}
llm["caveat"] = "full cards were written from all dev sentences (v2 cards contain eve/ckb dev analyses verbatim) -> optimistic; generic/no-card are leak-free"
dump("llm_new_languages", llm)

# 5. Ainu training-set accounting
if (ROOT / "external/ainu/data/train.json").exists():   # raw NINJAL release (not redistributed)
    nin = sum(len(json.load(open(ROOT / f"external/ainu/data/{s}.json"))) for s in ("train", "dev", "test"))
    ain_tr = [r for r in train if r["lang"] == "ain"]
    dump("ainu_accounting", {"ninjal_rows_all_splits": nin, "ain_train_rows_final": len(ain_tr),
                             "by_source": dict(Counter(r["source"] for r in ain_tr))})
else:
    print("SKIP ainu_accounting: needs the raw NINJAL release in external/ainu/data/")

# 6. per-language data sizes (Table 1)
sizes = {l: {"train": sum(r["lang"] == l for r in train), "dev": sum(r["lang"] == l for r in dev),
             "test": sum(r["lang"] == l for r in test)} for l in sorted({r["lang"] for r in dev})}
dump("data_sizes", sizes)

# 7. ablations previously reported only in messages: type-mode, consistency voting, reranking
import contextlib, io, subprocess  # noqa: E402
import compose  # noqa: E402
abl = {}
if (ROOT / "preds/types_dev_v1cards.jsonl").exists():
    for tag, extra in [("lexicon_then_polygloss", []), ("lexicon_then_llm_types_then_polygloss", ["--types", "preds/types_dev_v1cards.jsonl"])]:
        with contextlib.redirect_stdout(io.StringIO()):
            r = compose.main(["--split", "dev", "--langs", "ami,tsu", "--draft", "preds/pg_zs_dev.jsonl", "--quiet"] + extra)
        abl[tag] = {l: round(r[l]["MER"], 3) for l in ("ami", "tsu")}
vote = ROOT / "preds/pg_zs_dev_vote_s08c5.jsonl"
subprocess.run([sys.executable, str(ROOT / "fm27/consistency.py"), "--target", "preds/pg_zs_dev.jsonl", "--pool",
                "preds/pg_zs_dev.jsonl", "preds/pg_zs_test.jsonl", "--share", "0.8", "--count", "5", "--out", str(vote)],
               cwd=ROOT, capture_output=True)
for tag, draft in [("core_zero_shot_draft", "preds/pg_zs_dev.jsonl"), ("core_voted_draft", str(vote))]:
    o = ROOT / f"preds/_tmp_{tag}.jsonl"
    subprocess.run([sys.executable, str(ROOT / "fm27/morph_compose.py"), "--split", "dev", "--draft", draft, "--preset", "best",
                    "--out", str(o)], cwd=ROOT, capture_output=True)
    r = report(load(o), dev, quiet=True)
    abl[tag] = {"existing": round(r["AVG_existing"]["MER"], 4), "new": round(r["AVG_new"]["MER"], 4)}
for tag, sets in [("core_plus_rerank_word", ["rerank=word"])]:
    o = ROOT / f"preds/_tmp_{tag}.jsonl"
    subprocess.run([sys.executable, str(ROOT / "fm27/morph_compose.py"), "--split", "dev", "--draft", "preds/pg_zs_dev.jsonl",
                    "--preset", "best", "--out", str(o), "--set"] + sets, cwd=ROOT, capture_output=True)
    if o.exists():
        r = report(load(o), dev, quiet=True)
        abl[tag] = {"existing": round(r["AVG_existing"]["MER"], 4), "new": round(r["AVG_new"]["MER"], 4)}
dump("ablations", abl)

# 8. same-source training counts, duplicate transcriptions, transfer ablation, LLM/vote settings
SAME_SOURCE = {"git": "sigmorphon_st", "lez": "sigmorphon_st", "ntu": "sigmorphon_st", "nyb": "sigmorphon_st",
               "ain": "wav2gloss", "jya": "japhug_grammar_data"}
ss = {}
for l in sorted({r["lang"] for r in dev}):
    rows = [r for r in train if r["lang"] == l]
    src = Counter(r["source"] for r in rows)
    same = sum(v for k, v in src.items() if SAME_SOURCE.get(l) and (k == SAME_SOURCE[l] or k == "glosslm:" + SAME_SOURCE[l]))
    ss[l] = {"train_rows": len(rows), "same_source_rows": same, "by_source": dict(src),
             "distinct_transcriptions": len({r["transcription"] for r in rows})}
dump("same_source_counts", ss)
abl2 = {}
for tag, sets in [("uniform", []), ("uniform_no_transfer", ["transfer=off"])]:
    o = ROOT / f"preds/_tmp_{tag}.jsonl"
    subprocess.run([sys.executable, str(ROOT / "fm27/morph_compose.py"), "--split", "dev", "--draft", "preds/pg_zs_dev.jsonl",
                    "--preset", "uniform", "--out", str(o)] + (["--set"] + sets if sets else []), cwd=ROOT, capture_output=True)
    r = report(load(o), dev, quiet=True)
    abl2[tag] = {k: round(v["MER"], 4) for k, v in r.items()}
    o.unlink(missing_ok=True)
dump("transfer_ablation", abl2)
dump("llm_settings", {"model": "Qwen/Qwen3-32B-AWQ", "engine": "vLLM 0.34 (V1), tensor_parallel=2, 2x T4, fp16, enforce_eager",
                      "max_model_len": 8192, "temperature": 0.0, "max_tokens": 1024, "thinking": False,
                      "new_lang_references": "all other dev sentences of the language (LOO on dev; all dev at test)",
                      "other_lang_references": "8 TF-IDF char 2-5gram nearest train sentences (+3 dev at test); no card except Japhug",
                      "extra_blocks": "card; up to 3 retrieved other-source examples; per-word lexicon evidence (top-3); "
                                      "public-dictionary entries for unattested words (generic/no-card runs and later); PolyGloss draft",
                      "vote": {"share": 0.8, "count": 5, "pool": "gold-free PolyGloss drafts of dev+test inputs"}})
