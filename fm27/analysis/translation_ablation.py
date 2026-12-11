"""Translation ablation of the draft (paper Analysis, last paragraph): greedy PolyGloss drafts with the translation,
without it, and with a shuffled translation, scored on the development sentences that have a translation.
    python fm27/analysis/translation_ablation.py   -> results/translation_ablation.json
(written 4 Dec 2026 to make the record of 23 Nov reproducible; it reproduces that record.)"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
from evaluate import load, report

dev = [r for r in load(ROOT / "data/dev.jsonl") if r.get("translation")]
out = {}
for name, f in (("with_translation", "pg_zs_dev_greedy"), ("no_translation", "pg_zs_dev_notrans"),
                ("shuffled_translation", "pg_zs_dev_shuftrans")):
    preds = load(ROOT / f"preds/{f}.jsonl")
    out[name] = {k: {m: round(v.get(src, float("nan")), 3) for m, src in (("MER", "MER"), ("stemF1", "stem_f1"), ("gramF1", "gram_f1"))}
                 for k, v in report(preds, dev, quiet=True).items()}
if __name__ == "__main__":
    json.dump(out, open(ROOT / "results/translation_ablation.json", "w"), indent=1)
    print({k: (v["AVG_existing"]["MER"], v["AVG_new"]["MER"]) for k, v in out.items()})
