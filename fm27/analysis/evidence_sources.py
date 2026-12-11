"""Which evidence should Core's word lexicon use for the four low-resource languages? (analysis, not a selection:
no submitted run changes; requested by the third review, point 2 of the second note)
Three fixed variants:
  pooled       current: other-source training rows at weight 0.2 pooled with the references (v7)
  target_only  references only: the languages' other-source training rows are dropped entirely
  precedence   references decide for word forms they attest; other-source rows only for the rest (src_prec)
Scored by leave-one-out on the development sentences (ami, tsu, eve, ckb) and on the Amis/Tsou split halves
(Core alone, and the hybrid with the cached LLM outputs).
    python fm27/analysis/evidence_sources.py      -> results/evidence_sources.json
"""
import collections, contextlib, io, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27")); sys.path.insert(0, str(ROOT / "fm27/tuning"))
import morph_compose as mc
import splithalf as SH
from lexicon import gloss_words
from precedence import hybrid, mer, PRESET

LANGS = ["ami", "tsu", "eve", "ckb"]
VARIANTS = {"pooled": (None, False), "target_only": (None, True), "precedence": ({"src_prec": True}, False)}


def main():
    train, dev = mc.load(ROOT / "data/train.jsonl"), mc.load(ROOT / "data/dev.jsonl")
    train_t = [r for r in train if r["lang"] not in LANGS]
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    devd = {r["id"]: r for r in dev}
    llm = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in SH.load(ROOT / "preds/splithalf_llm_generic_auto.jsonl")}
    out = {"loo": {}, "splithalf": {}}
    for name, (over, drop) in VARIANTS.items():
        tr = train_t if drop else train
        with contextlib.redirect_stdout(io.StringIO()):
            _, res = mc.run("dev", LANGS, str(ROOT / "preds/pg_zs_dev.jsonl"), "v7", overrides=over, quiet=True, data=(tr, dev))
        out["loo"][name] = {l: round(res[l]["MER"], 4) for l in LANGS}
        E = {"core": {}, "hybrid": {}}
        for seed, fold, lang, A, B in SH.splits():
            if lang not in ("ami", "tsu"):
                continue
            cfg = mc.lang_cfg(lang, PRESET, over)
            st = mc.LangState(lang, tr, A, {k: v for k, v in draft.items() if k in {x["id"] for x in A}}, cfg)
            for r in B:
                k = (seed, fold, r["id"])
                if k not in llm:
                    continue
                g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, {}, collections.defaultdict(int), None)
                g = g if gloss_words(g) else "???"
                E["core"][(seed, r["id"])] = mer(g, r["glosses"])
                E["hybrid"][(seed, r["id"])] = mer(hybrid(lang, A, r, g, llm[k]), r["glosses"])
        sh = SH.summarise(E, lambda i: devd[i]["lang"], ["ami", "tsu"], base="core")
        out["splithalf"][name] = {l: {k: v for k, v in sh[l].items() if not k.startswith("delta")} for l in sh}
        print(name, out["loo"][name], out["splithalf"][name], flush=True)
    json.dump(out, open(ROOT / "results/evidence_sources.json", "w"), indent=1)


if __name__ == "__main__":
    main()
