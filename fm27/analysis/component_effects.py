"""What each Core component corrects and what it damages (third review, second note, point 5; analysis only).
Leave-one-out on the development sentences, cumulative variants:
  draft        PolyGloss beam 1
  lexicon      + word lexicon (transfer off, tag mapping off)
  transfer     + morpheme-level transfer (tag mapping off)
  core         + tag mapping (the four low-resource languages) = Core v7
  core+morph   + reference-guided re-segmentation of unknown words from the morpheme lexicon (morph=known)
For each step, words (in sentences where both lines and the gold have equally many words) that the step corrects
(wrong before, right after) and damages (right before, wrong after), and the MER. Amis and Tsou are also scored on
the split halves (references from one half), where leave-one-out is optimistic.
    python fm27/analysis/component_effects.py      -> results/component_effects.json
"""
import collections, contextlib, io, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
import morph_compose as mc
import splithalf as SH
from lexicon import gloss_words
from evaluate import safe
from glossing.eval import _error_rate
from glossing.igt import gloss_string_to_morpheme_glosses as M

LANGS = ["git", "ain", "lez", "ntu", "nyb", "jya", "ami", "tsu", "eve", "ckb"]
STEPS = [("lexicon", {"transfer": "off", "tagmap": False}), ("transfer", {"tagmap": False}), ("core", {}),
         ("core+morph", {"morph": "known"})]


def smer(p, g):
    return _error_rate([M(safe(p))], [M(g)])


def compare(before, after, gold):
    c = collections.Counter()
    for i, g in gold.items():
        G, B, A = gloss_words(g), gloss_words(before[i]), gloss_words(after[i])
        if not (len(G) == len(B) == len(A)):
            c["sentences_skipped"] += 1
            continue
        for gw, bw, aw in zip(G, B, A):
            c["words"] += 1
            if bw != gw and aw == gw:
                c["corrected"] += 1
            elif bw == gw and aw != gw:
                c["damaged"] += 1
            elif bw != aw:
                c["changed_still_wrong"] += 1
    return dict(c)


def main():
    train, dev = mc.load(ROOT / "data/train.jsonl"), mc.load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    out = {"loo": {}, "halves": {}}
    for lang in LANGS:
        gold = {r["id"]: r["glosses"] for r in dev if r["lang"] == lang}
        prev, prev_name = {i: draft[i]["glosses"] for i in gold}, "draft"
        res = {"draft": {"MER": round(sum(smer(prev[i], g) for i, g in gold.items()) / len(gold), 4)}}
        for name, over in STEPS:
            with contextlib.redirect_stdout(io.StringIO()):
                p, _ = mc.run("dev", [lang], str(ROOT / "preds/pg_zs_dev.jsonl"), "v7", overrides=dict(over), quiet=True, data=(train, dev))
            cur = {x["id"]: x["glosses"] for x in p}
            res[name] = {"MER": round(sum(smer(cur[i], g) for i, g in gold.items()) / len(gold), 4),
                         f"vs_{prev_name}": compare(prev, cur, gold)}
            prev, prev_name = cur, name
        out["loo"][lang] = res
        print(lang, {k: v["MER"] for k, v in res.items()}, flush=True)
    # split halves, Amis and Tsou: same steps, references = one half
    for lang in ("ami", "tsu"):
        res = collections.defaultdict(lambda: collections.Counter())
        mers = collections.defaultdict(list)
        for seed, fold, l, A, B in SH.splits():
            if l != lang:
                continue
            kind = "blocked" if seed == "blocked" else "random"
            gold = {r["id"]: r["glosses"] for r in B}
            prev, prev_name = {i: draft[i]["glosses"] for i in gold}, "draft"
            mers[(kind, "draft")] += [smer(prev[i], g) for i, g in gold.items()]
            for name, over in STEPS:
                cfg = mc.lang_cfg(lang, "best", dict(over))
                st = mc.LangState(lang, train, A, {k: v for k, v in draft.items() if k in {x["id"] for x in A}}, cfg)
                cur = {}
                for r in B:
                    g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, {}, collections.defaultdict(int), None)
                    cur[r["id"]] = g if gloss_words(g) else "???"
                mers[(kind, name)] += [smer(cur[i], g) for i, g in gold.items()]
                res[(kind, name)].update(compare(prev, cur, gold))
                prev, prev_name = cur, name
        out["halves"][lang] = {f"{k}_{n}": {"MER": round(sum(mers[(k, n)]) / len(mers[(k, n)]), 4), **dict(res.get((k, n), {}))}
                               for (k, n) in mers}
        print(lang, "halves", {k: v["MER"] for k, v in out["halves"][lang].items()}, flush=True)
    json.dump(out, open(ROOT / "results/component_effects.json", "w"), indent=1)


if __name__ == "__main__":
    main()
