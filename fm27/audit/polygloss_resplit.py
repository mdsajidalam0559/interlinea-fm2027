"""P3, observed: which ST2027 development sentences the PolyGloss pretraining code puts in its training data, and the
draft's development MER on those versus the rest.

polygloss-code (commit 5eef132) src/dataset/prepare_dataset.py loads `lecslab/polygloss-corpus` (default
configuration), drops rows without transcription or glosses, and for pretraining concatenates train + dev and
re-splits 90/10 with `train_test_split(test_size=0.1, seed=0)`. We replay that on the corpus (revision 119dc241,
external/polygloss-corpus/data/{train,dev,test}-*.parquet) with datasets==3.5.0, the version polygloss-code pins.

    <venv with datasets==3.5.0>/bin/python fm27/audit/polygloss_resplit.py split   -> results/polygloss_resplit_membership.json
    python fm27/audit/polygloss_resplit.py mer                                     -> results/polygloss_resplit.json

Membership is matched by glottocode + accent-insensitive transcription key. Whether the released checkpoint was
trained with this code path (corpus revision, order, configuration) is not observable; the MER comparison between the
replayed training split and the replayed validation split (a random tenth) is consistent with exposure, not proof.
Sentences absent from the replayed corpus are reported as a separate group. Primary pooled test: all six languages.
"""
import collections, json, pathlib, re, sys, unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "external/polygloss-corpus/data"
LANGS = {"git": "gitx1241", "lez": "lezg1247", "ntu": "natu1246", "nyb": "nyan1302", "ain": "ainu1240", "jya": "japh1234"}


def key(s):
    s = unicodedata.normalize("NFD", str(s or "")).lower()
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[-=.~]", "", s)
    return "".join(w for w in (re.sub(r"[^\w]", "", t) for t in s.split()) if w)


def cmd_split():
    import datasets
    assert datasets.__version__ == "3.5.0", datasets.__version__
    ds = datasets.load_dataset("parquet", data_files={s: str(DATA / f"{s}-00000-of-00001.parquet")
                                                      for s in ("train", "dev", "test")})
    ds = ds.filter(lambda x: x["transcription"] is not None and x["glosses"] is not None)   # _filter
    pre = datasets.concatenate_datasets([ds["train"], ds["dev"]]).train_test_split(test_size=0.1, seed=0)
    where = collections.defaultdict(set)
    for part, d in (("pretrain_train", pre["train"]), ("pretrain_dev", pre["test"]), ("test", ds["test"])):
        for t, g in zip(d["transcription"], d["glottocode"]):
            where[(g, key(t))].add(part)
    dev = [json.loads(l) for l in open(ROOT / "data/dev.jsonl", encoding="utf-8")]
    out = {"sizes": {"pretrain_train": len(pre["train"]), "pretrain_dev": len(pre["test"]), "test": len(ds["test"])},
           "membership": {}}
    for r in dev:
        if r["lang"] in LANGS:
            out["membership"][r["id"]] = sorted(where.get((LANGS[r["lang"]], key(r["transcription"])), []))
    c = collections.Counter((r["lang"], "+".join(out["membership"][r["id"]]) or "absent") for r in dev if r["lang"] in LANGS)
    out["counts"] = {f"{l}:{p}": n for (l, p), n in sorted(c.items())}
    print(json.dumps(out["sizes"]), json.dumps(out["counts"], indent=1))
    json.dump(out, open(ROOT / "results/polygloss_resplit_membership.json", "w"), indent=1)


def cmd_mer():
    import random
    sys.path.insert(0, str(ROOT / "fm27"))
    from glossing.eval import _error_rate
    from glossing.igt import gloss_string_to_morpheme_glosses as M
    from evaluate import safe
    from polygloss_infer import parse_interleaved
    mem = json.load(open(ROOT / "results/polygloss_resplit_membership.json"))["membership"]
    dev = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/dev.jsonl", encoding="utf-8")}
    draft = {}
    for l in open(ROOT / "preds/pg_zs_dev.jsonl", encoding="utf-8"):
        d = json.loads(l)
        draft[d["id"]] = parse_interleaved(d["nbest"][0]["raw"])[0]
    res = {}
    rng = random.Random(0)
    groups = {}
    for lang in LANGS:
        # three groups (second review of bundle 6, finding 1): in the replayed training split; in the replayed
        # validation split only (the random tenth); absent from the replayed corpus (not a random draw)
        grp = collections.defaultdict(list)
        for i, m in mem.items():
            r = dev[i]
            if r["lang"] != lang:
                continue
            g = "train" if "pretrain_train" in m else "validation_only" if "pretrain_dev" in m else "absent"
            grp[g].append(_error_rate([M(safe(draft[i]))], [M(r["glosses"])]))
        a, b = grp["train"], grp["validation_only"]
        row = {k: {"n": len(v), "draft_mer": round(sum(v) / len(v), 4)} for k, v in grp.items() if v}
        obs = sum(b) / len(b) - sum(a) / len(a)
        pool, n, hits = a + b, len(a), 0
        for _ in range(10000):   # one-sided permutation test, validation-only minus train
            rng.shuffle(pool)
            hits += (sum(pool[n:]) / len(b) - sum(pool[:n]) / n) >= obs - 1e-12
        row["difference_validation_minus_train"] = round(obs, 4)
        row["p_one_sided_permutation"] = round((hits + 1) / 10001, 4)
        res[lang] = row
        groups[lang] = (a, b)
        print(lang, row)

    def stratified(langs):   # sum of per-language mean differences, labels permuted within language
        stat = lambda G: sum(sum(G[l][1]) / len(G[l][1]) - sum(G[l][0]) / len(G[l][0]) for l in langs)
        obs, hits = stat(groups), 0
        for _ in range(10000):
            G = {}
            for l in langs:
                pool = groups[l][0] + groups[l][1]
                rng.shuffle(pool)
                G[l] = (pool[:len(groups[l][0])], pool[len(groups[l][0]):])
            hits += stat(G) >= obs - 1e-12
        return {"languages": langs, "sum_of_differences": round(obs, 4), "p_one_sided_permutation": round((hits + 1) / 10001, 4)}
    res["stratified_all_six"] = stratified(list(LANGS))                          # primary
    res["stratified_without_ain_sensitivity"] = stratified([l for l in LANGS if l != "ain"])
    print(res["stratified_all_six"], res["stratified_without_ain_sensitivity"])
    json.dump(res, open(ROOT / "results/polygloss_resplit.json", "w"), indent=1)


if __name__ == "__main__":
    {"split": cmd_split, "mer": cmd_mer}[sys.argv[1]]()
