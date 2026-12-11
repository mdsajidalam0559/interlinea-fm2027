"""Test-time hybrid of Core and the LLM (rule fixed on the split-half protocol, fm27/hybrid_splithalf.py):
for each word, Core's gloss if the word form occurs in the language's reference (development) sentences, else the
LLM's gloss; whole sentence from the LLM if the two outputs are not word-aligned.
  python fm27/hybrid.py --core preds/v6_main_core_core_test.jsonl --llm preds/llm_test_clean2_b4.jsonl --out preds/hybrid_test.jsonl"""
import argparse, json, pathlib, sys
from collections import Counter
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa

load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
ap = argparse.ArgumentParser()
ap.add_argument("--core", required=True); ap.add_argument("--llm", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--langs", default="ami,tsu,eve,ckb"); ap.add_argument("--split", default="test")
ap.add_argument("--types", default="", help="word-type LLM glosses for unattested words (fm27/tuning/TYPES_RULE.md)")
a = ap.parse_args()
langs = a.langs.split(",")
dev = [r for r in load(ROOT / "data/dev.jsonl") if r["lang"] in langs]
rows = {(r["lang"], r["id"]): r for r in load(ROOT / f"data/{a.split}.jsonl") if r["lang"] in langs}
core = {(x["lang"], x["id"]): x["glosses"] for x in load(a.core)}
llm = {(x["lang"], x["id"]): x["glosses"] for x in load(a.llm)}
lex = {l: Lexicon().add([r for r in dev if r["lang"] == l]).d[l] for l in langs}
tg = {l: {} for l in langs}
for x in (load(a.types) if a.types else []):
    if x["lang"] in tg and x["gloss"]:
        tg[x["lang"]][x["type"]] = x["gloss"]
stats = Counter()
with open(a.out, "w", encoding="utf-8") as f:
    for k, r in rows.items():
        lang = k[0]
        cg, lg = core.get(k, ""), llm.get(k, "")
        words = trans_words(r["transcription"])
        c, l = gloss_words(cg), gloss_words(lg)
        if not lg:
            out = cg; stats[(lang, "no_llm")] += 1
        elif not (len(c) == len(l) == len(words)):
            out = lg; stats[(lang, "misaligned_llm")] += 1
        else:
            o = []
            for w, x, y in zip(words, c, l):
                if key(w) in lex[lang]:
                    o.append(x); stats[(lang, "w_core")] += 1
                else:
                    t = tg[lang].get(key(w))
                    o.append(t or y); stats[(lang, "w_type" if t else "w_llm")] += 1
            out = " ".join(o)
        f.write(json.dumps({"id": r["id"], "lang": lang, "glosses": out}, ensure_ascii=False) + "\n")
print(dict(sorted(stats.items())))
