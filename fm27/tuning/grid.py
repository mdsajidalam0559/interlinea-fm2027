"""Per-sentence leave-one-out dev MER of Core under a grid of settings, for the six Core-only languages.
   python fm27/tuning/grid.py            -> results/tuning_grid.jsonl  (one row per lang, config, sentence)
   python fm27/tuning/grid.py 2          -> results/tuning_grid2.jsonl (second grid: transfer details)
Selection is evaluated honestly in fm27/tuning/select_settings.py (choose on one half of dev, score on the other)."""
import contextlib, io, itertools, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27")); sys.path.insert(0, str(ROOT / "fm27/analysis"))
import morph_compose as mc
from common import sent_mer

LANGS = ["git", "ain", "lez", "ntu", "nyb", "jya"]
GRID = []
for share, mis, tr, amb in itertools.product([0.6, 0.8, 0.9], ["keep", "align"], ["off", "all"], ["draft", "draft_if_cand"]):
    GRID.append(dict(min_count=1, min_share=share, misalign=mis, transfer=tr, t_count=1, t_share=0.6, amb=amb))
GRID.append(dict(min_count=10**9, min_share=1.0, misalign="keep", transfer="off", amb="draft"))   # = draft only

# Second grid (added 2 Dec after the first selection; same selection rule over both): transfer details around the
# uniform setting and the per-language Ainu setting.
GRID2 = []
for base in [dict(misalign="keep", amb="draft_if_cand"), dict(misalign="keep", amb="draft")]:
    for t_share, t_count, t_keys, t_rare, morph in itertools.product([0.5, 0.8], [1, 2], ["surface", "both"], [0.0, 0.1], ["off", "known"]):
        GRID2.append(dict(min_count=1, min_share=0.9, transfer="all", t_share=t_share, t_count=t_count, t_keys=t_keys,
                          t_rare=t_rare, morph=morph, **base))

def name(c):
    if c["min_count"] > 10**8:
        return "draft_only"
    n = f"s{c['min_share']}_{c['misalign']}_t{c['transfer']}_{c['amb']}"
    if "t_keys" in c:
        n += f"_ts{c['t_share']}_tc{c['t_count']}_{c['t_keys']}_tr{c['t_rare']}_m{c['morph']}"
    return n

def main():
    second = sys.argv[1:] == ["2"]
    train, dev = mc.load(ROOT / "data/train.jsonl"), mc.load(ROOT / "data/dev.jsonl")
    gold = {r["id"]: r["glosses"] for r in dev}
    out = open(ROOT / ("results/tuning_grid2.jsonl" if second else "results/tuning_grid.jsonl"), "w")
    for lang in LANGS:
        for c in (GRID2 if second else GRID):
            ov = dict(c)
            with contextlib.redirect_stdout(io.StringIO()):
                preds, _ = mc.run("dev", [lang], str(ROOT / "preds/pg_zs_dev.jsonl"), "uniform", overrides=ov, quiet=True, data=(train, dev))
            for p in preds:
                out.write(json.dumps({"lang": lang, "cfg": name(c), "id": p["id"], "mer": sent_mer(p["glosses"], gold[p["id"]])}) + "\n")
            out.flush()
            print(lang, name(c), flush=True)

if __name__ == "__main__":
    main()
