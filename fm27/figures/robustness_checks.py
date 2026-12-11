"""Cheap CPU robustness checks for paper/novelty_extra/ASSESSMENT.md (about 2 min, <400 MB, one process).

R1  Where does the Core gain on train-pool languages come from?  Core (preset best) is scored leave-one-sentence-out
    with the *other development sentences* in the lexicons.  Here the development set is removed from the references
    entirely (train only), which is the stricter "unseen text" reading of the dev score.
R2  Blocked evaluation for Amis / Tsou: each half of the story (by id order) is glossed from the other half only,
    instead of leave-one-sentence-out (n-1 neighbours from the same story).

R3  Duplicate-stratified scores (see duplicates()).

  python fm27/figures/robustness_checks.py     ->  paper/novelty_extra/robustness_checks.json   (R1, R2; about 4 min)
  python fm27/figures/robustness_checks.py dup ->  adds R3 to the same file                     (seconds)
"""
import json
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
import morph_compose as mc  # noqa: E402
from evaluate import score  # noqa: E402

OUT = ROOT / "paper/novelty_extra/robustness_checks.json"


def predict(st, rows, draft, cfg, hold=False):
    preds = []
    for r in rows:
        if hold:
            st.hold(r)
        g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, None, defaultdict(int))
        if hold:
            st.release()
        preds.append({"id": r["id"], "glosses": g if mc.gloss_words(g) else "???"})
    return preds


def main():
    train, dev = mc.load(ROOT / "data/train.jsonl"), mc.load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    res = {"R1_train_only_refs": {}, "R2_blocked_halves": {}}
    for lang in ("git", "ain", "lez", "ntu", "nyb", "jya"):
        rows = [r for r in dev if r["lang"] == lang]
        cfg = mc.lang_cfg(lang, "best")
        pg = score([{"glosses": draft[r["id"]]["glosses"]} for r in rows], rows)["MER"]
        loo = score(predict(mc.LangState(lang, train, dev, draft, cfg), rows, draft, cfg, hold=True), rows)["MER"]
        tr = score(predict(mc.LangState(lang, train, dev, draft, cfg, use_dev=False), rows, draft, cfg), rows)["MER"]
        res["R1_train_only_refs"][lang] = {"n": len(rows), "polygloss": round(pg, 4), "core_loo_dev_refs": round(loo, 4),
                                           "core_train_only_refs": round(tr, 4)}
        print(lang, res["R1_train_only_refs"][lang], flush=True)
    for lang in ("ami", "tsu"):
        rows = sorted([r for r in dev if r["lang"] == lang], key=lambda r: r["id"])
        cfg = mc.lang_cfg(lang, "best")
        h = len(rows) // 2
        halves = [rows[:h], rows[h:]]
        preds = []
        for a, b in ((0, 1), (1, 0)):          # gloss half a from half b
            other = [r for r in dev if r["lang"] != lang] + halves[b]
            st = mc.LangState(lang, train, other, draft, cfg)
            preds += predict(st, halves[a], draft, cfg)
        by = {p["id"]: p for p in preds}
        blocked = score([by[r["id"]] for r in rows], rows)["MER"]
        loo = score(predict(mc.LangState(lang, train, dev, draft, cfg), rows, draft, cfg, hold=True), rows)["MER"]
        pg = score([{"glosses": draft[r["id"]]["glosses"]} for r in rows], rows)["MER"]
        res["R2_blocked_halves"][lang] = {"n": len(rows), "polygloss": round(pg, 4), "core_loo": round(loo, 4),
                                          "core_blocked_2fold": round(blocked, 4), "refs_per_fold": [len(halves[1]), len(halves[0])]}
        print(lang, res["R2_blocked_halves"][lang], flush=True)
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    old.update(res)
    OUT.write_text(json.dumps(old, indent=1))
    print("wrote", OUT)




def duplicates():
    """R3  Duplicate-stratified scores (seconds): development sentences whose normalised transcription also occurs
    among the training rows of the language versus the rest, draft and Core, from paper/analysis_extra/sentence_mer.csv.

      python fm27/figures/robustness_checks.py dup
    """
    import csv
    import re
    norm = lambda s: re.sub(r"[\W_]+", "", s.lower())
    seen = defaultdict(set)
    for r in mc.load(ROOT / "data/train.jsonl"):
        seen[r["lang"]].add(norm(r["transcription"]))
    dev = {r["id"]: r for r in mc.load(ROOT / "data/dev.jsonl")}
    acc = defaultdict(lambda: [0, 0.0, 0.0])
    for r in csv.DictReader(open(ROOT / "paper/analysis_extra/sentence_mer.csv", encoding="utf-8")):
        d = dev[r["id"]]
        k = (r["lang"], "in_train" if norm(d["transcription"]) in seen[r["lang"]] else "novel")
        acc[k][0] += 1; acc[k][1] += float(r["mer_pg"]); acc[k][2] += float(r["mer_best"])
    out = {f"{l}/{s}": {"n": n, "polygloss": round(a / n, 4), "core": round(b / n, 4)} for (l, s), (n, a, b) in sorted(acc.items())}
    for k, v in out.items():
        print(k, v)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["R3_duplicate_stratified"] = out
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    duplicates() if sys.argv[1:] == ["dup"] else main()
