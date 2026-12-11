"""Do correct alternatives already occur in the draft's 4-best beams? (third review, second note, point 4)
If they do, selecting among beams is the bottleneck; if not, a reranker has little to work with.
Per language (development sentences; draft = PolyGloss interleaved, beam 4):
  - sentence level: MER of beam 1, and oracle MER when the best of the 4 beams is chosen with the gold;
  - word level (sentences whose beam-1 line and gold line have equally many words): for each word that beam 1
    gets wrong, whether another beam has the gold gloss at the same position (beams with that word count);
    split into structural errors (beam 1 has a different number of morphemes than the gold) and the rest.
    python fm27/analysis/beam_oracle.py      -> results/beam_oracle.json
"""
import collections, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import gloss_words

LANGS = ["git", "ain", "lez", "ntu", "nyb", "ami", "eve", "jya", "ckb", "tsu"]


def mer(p, g):   # per-sentence MER as the official scorer computes it (mean of these = MER)
    from glossing.eval import _error_rate
    from glossing.igt import gloss_string_to_morpheme_glosses as m
    from evaluate import safe
    return _error_rate([m(safe(p or ""))], [m(g)])


def nmorph(w):
    return len([m for m in w.replace("=", "-").split("-") if m])


def main():
    dev = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/dev.jsonl", encoding="utf-8")}
    out = {}
    agg = collections.defaultdict(lambda: collections.Counter())
    sent = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for l in open(ROOT / "preds/pg_zs_dev.jsonl", encoding="utf-8"):
        d = json.loads(l)
        g = dev[d["id"]]["glosses"]; lang = dev[d["id"]]["lang"]
        beams = [b["glosses"] for b in d["nbest"]]
        m = [mer(b, g) for b in beams]
        s = sent[lang]; s[0] += m[0]; s[1] += min(m); s[2] += 1
        G, B1 = gloss_words(g), gloss_words(beams[0])
        if len(G) != len(B1):
            agg[lang]["sent_misaligned"] += 1
            continue
        others = [gloss_words(b) for b in beams[1:]]
        others = [o for o in others if len(o) == len(G)]
        for j, (gw, bw) in enumerate(zip(G, B1)):
            if gw == bw:
                continue
            kind = "structural" if nmorph(gw) != nmorph(bw) else "same_structure"
            agg[lang][f"{kind}_wrong"] += 1
            if any(o[j] == gw for o in others):
                agg[lang][f"{kind}_in_other_beam"] += 1
    for lang in LANGS:
        s, a = sent[lang], agg[lang]
        r = {"n": s[2], "mer_beam1": round(s[0] / s[2], 4), "mer_oracle_of_4": round(s[1] / s[2], 4),
             "sentences_misaligned": a["sent_misaligned"]}
        for k in ("structural", "same_structure"):
            w, i = a[f"{k}_wrong"], a[f"{k}_in_other_beam"]
            r[f"{k}_wrong_words"] = w
            r[f"{k}_gold_in_other_beam"] = i
            r[f"{k}_share_recoverable"] = round(i / w, 3) if w else None
        out[lang] = r
        print(lang, r)
    json.dump(out, open(ROOT / "results/beam_oracle.json", "w"), indent=1)


if __name__ == "__main__":
    main()
