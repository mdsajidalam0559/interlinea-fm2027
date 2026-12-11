"""Word-level hybrid of Core and the LLM, evaluated on the split-half protocol (no GPU needed).
Chronology (review F08): the hybrid was defined AFTER the whole-sentence LLM vs Core split-half comparison; the rule
(Core's gloss if the word form occurs in the reference half with count >= MINC, else the LLM's) was written down before
its own split-half numbers were computed; MINC=1 is the rule, MINC=2 the one variant also examined. These are
selection-set observations, not an independent confirmation.
  python fm27/hybrid_splithalf.py [llm_splithalf_preds.jsonl [out.json]]   -> results/hybrid_splithalf.json
Earlier card version (three statements derived from dev sentences; the run the hybrid was defined after):
  python fm27/hybrid_splithalf.py preds/splithalf_earlier_cards/v2_devstatements/splithalf_llm_generic_auto.jsonl \
         results/hybrid_splithalf_earlier_cards_v2.json"""
import json, pathlib, random, sys
from collections import defaultdict
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa
import splithalf as SH
from glossing import evaluate_glosses

load = SH.load
dev = {r["id"]: r for r in load(ROOT / "data/dev.jsonl")}
core = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in load(ROOT / "preds/splithalf_core.jsonl")}
LLM_PATH = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "preds/splithalf_llm_generic_auto.jsonl"
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/hybrid_splithalf.json"
llm = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in load(LLM_PATH)}

def mer(pred, gold):
    return evaluate_glosses(predicted_glosses=[pred], gold_glosses=[gold])["morphemes"]["error_rate"]

def hybrid(lang, refs, r, cg, lg, minc):
    lex = Lexicon().add(refs).d[lang]
    words = trans_words(r["transcription"])
    c, l = gloss_words(cg), gloss_words(lg)
    if not (len(c) == len(l) == len(words)):
        return lg, 0, 0
    out, nc = [], 0
    for w, a, b in zip(words, c, l):
        k = key(w)
        if k in lex and sum(lex[k].values()) >= minc:
            out.append(a); nc += 1
        else:
            out.append(b)
    return " ".join(out), nc, len(words)

res = {"llm_predictions": str(LLM_PATH.relative_to(ROOT)) if LLM_PATH.is_relative_to(ROOT) else str(LLM_PATH)}
for minc in (1, 2):
    E = {"core": {}, "llm": {}, "hybrid": {}}          # system -> {(seed, id): err}; fold is implied by (seed, id)
    cov = defaultdict(lambda: [0, 0, 0])
    for seed, fold, lang, A, B in SH.splits():
        if lang not in ("ami", "tsu"):
            continue
        for r in B:
            k3 = (seed, fold, r["id"])
            if k3 not in core or k3 not in llm:
                continue
            h, nc, nw = hybrid(lang, A, r, core[k3], llm[k3], minc)
            cov[lang][0] += nc; cov[lang][1] += nw; cov[lang][2] += (nw == 0)
            for name, p in (("core", core[k3]), ("llm", llm[k3]), ("hybrid", h)):
                E[name][(seed, r["id"])] = mer(p, r["glosses"])
    out = SH.summarise(E, lambda i: dev[i]["lang"], ["ami", "tsu"], base="core")
    llm_base = SH.summarise({"llm": E["llm"], "hybrid": E["hybrid"]}, lambda i: dev[i]["lang"], ["ami", "tsu"], base="llm")
    for lang in out:
        out[lang].update({k: v for k, v in llm_base[lang].items() if k.startswith("delta")})
        out[lang]["words_from_core"] = round(cov[lang][0] / max(1, cov[lang][1]), 3)
        out[lang]["sentence_evaluations_misaligned_fallback_llm"] = cov[lang][2]
    res[f"minc{minc}"] = out
print(json.dumps(res, indent=1))
json.dump(res, open(OUT, "w"), indent=1)

# Word-level exact-match accuracy of Core and the LLM, split by whether the word form is attested in the
# reference half (all seeds/folds; sentences where all four word sequences align).
acc = defaultdict(lambda: [0, 0, 0])
for seed, fold, lang, A, B in SH.splits():
    if lang not in ("ami", "tsu"):
        continue
    lexd = Lexicon().add(A).d[lang]
    for r in B:
        k3 = (seed, fold, r["id"])
        w, g = trans_words(r["transcription"]), gloss_words(r["glosses"])
        c, l = gloss_words(core[k3]), gloss_words(llm[k3])
        if not (len(w) == len(g) == len(c) == len(l)):
            continue
        for wi, gi, ci, li in zip(w, g, c, l):
            t = f"{lang}_{'attested' if key(wi) in lexd else 'unattested'}"
            acc[t][0] += ci == gi; acc[t][1] += li == gi; acc[t][2] += 1
res["word_accuracy"] = {t: {"n": n, "core": round(a / n, 3), "llm": round(b / n, 3)} for t, (a, b, n) in sorted(acc.items())}
print(json.dumps(res["word_accuracy"], indent=1))
json.dump(res, open(OUT, "w"), indent=1)
