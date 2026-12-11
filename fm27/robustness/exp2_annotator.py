"""Experiment 2: same-annotator vs other-annotator reference sentences at matched k (Tsou, Amis).

  python fm27/robustness/exp2_annotator.py        -> exp2_raw_<lang>.csv, exp2_annotator.csv, exp2_table.md, exp2_table.tex

Tsou: 18 development sentences (one annotator, `tsou_data`) and 177 training rows of other provenance
(GlossLM/ODIN: examples from papers, other conventions).  Amis: 10 development sentences and 18 other rows.
Every development sentence is glossed with the Core hybrid (preset best = gate off, transfer, tag mapping) from
  same        k of the other development sentences (leave-one-out), tag mapping fit on their (draft, gold) pairs
  same_nomap  the same k sentences, tag mapping restricted to the tag inventory (no learned substitutions) --
              the matched control: no draft exists for the other-annotator rows, so `other` cannot learn any
  other       k random other-annotator rows of the same language (weight 1, nothing else in the lexicons)
Fresh draw per sentence, 20 seeds; the same RNG stream gives `same` and `same_nomap` identical sentences.
k = 0 is the draft through the pipeline with empty lexicons; `other` is also run with the whole other-annotator set.
Unlike the published learning curve, the other-annotator rows are NOT kept in the background of the `same` runs.
Also recorded per run: word coverage (share of the sentence's word tokens found in the reference word lexicon) and
precision (share of covered tokens whose most frequent reference gloss equals the gold word gloss) -- coverage is
the "language exposure" a reference set provides, precision is whether its convention is the right one.
"""
import csv
import random
from collections import defaultdict

from rcommon import DRAFT, NAMES, OUT, ROOT, f3, load, mc, np, paired_boot, predict, s3, sent_mer, summarise
from convention import Convention
from lexicon import gloss_words, trans_words

SEEDS = 20
EMPTY = {"glosses": ""}
KS = {"tsu": [1, 2, 5, 10, 17], "ami": [1, 2, 5, 9]}


def cov_prec(st, row):
    t, g = trans_words(row["transcription"]), gloss_words(row["glosses"])
    hits = [st.lex.lookup(st.lang, w, 1) for w in t]
    cov = sum(bool(h) for h in hits)
    ok = sum(bool(h) and h[0][0] == gw for h, gw in zip(hits, g)) if len(t) == len(g) else -1
    return len(t), cov, ok


def run_lang(lang, train, dev, draft):
    cfg = mc.lang_cfg(lang, "best")
    dev_l = [mc.clean_row(r) for r in dev if r["lang"] == lang]
    other = [mc.clean_row(r) for r in train if r["lang"] == lang]
    rows = []

    def record(cond, k, seed, r, st):
        nt, cov, ok = cov_prec(st, r)
        rows.append([lang, cond, k, seed, r["id"], f'{sent_mer(predict(st, r, draft.get(r["id"], EMPTY), cfg), r["glosses"]):.6f}',
                     f'{sent_mer(predict(st, r, EMPTY, cfg), r["glosses"]):.6f}', nt, cov, ok])

    st = mc.LangState(lang, [], [], draft, cfg)
    st_all = mc.LangState(lang, [], other, draft, cfg)
    for r in dev_l:
        record("none", 0, 0, r, st)
        record("other", len(other), 0, r, st_all)
    for seed in range(SEEDS):
        rng = random.Random(1000 * seed + 23)
        for k in KS[lang]:
            for i, r in enumerate(dev_l):
                refs = rng.sample(dev_l[:i] + dev_l[i + 1:], k)
                st = mc.LangState(lang, [], refs, draft, cfg)
                record("same", k, seed, r, st)
                st.static_conv = Convention().fit_inventory(refs)
                record("same_nomap", k, seed, r, st)
                st = mc.LangState(lang, [], rng.sample(other, k), draft, cfg)
                record("other", k, seed, r, st)
        print(lang, "seed", seed, "done", flush=True)
    with open(OUT / f"exp2_raw_{lang}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lang", "refs", "k", "seed", "id", "mer_hybrid", "mer_lexonly", "n_words", "n_covered", "n_correct"])
        w.writerows(rows)
    nw = lambda rs: np.mean([len(trans_words(r["transcription"])) for r in rs])
    return dict(n_dev=len(dev_l), n_other=len(other), words_dev=float(nw(dev_l)), words_other=float(nw(other)))


def summarise_lang(lang, info):
    raw = list(csv.DictReader(open(OUT / f"exp2_raw_{lang}.csv")))
    ids = sorted({r["id"] for r in raw})
    out, sent = [], {}
    for cond in ("none", "same", "same_nomap", "other"):
        for k in sorted({int(r["k"]) for r in raw if r["refs"] == cond}):
            R = [r for r in raw if r["refs"] == cond and int(r["k"]) == k]
            d = dict(lang=lang, refs=cond, k=k)
            for col in ("mer_hybrid", "mer_lexonly"):
                per_seed = defaultdict(list)
                per_id = defaultdict(list)
                for r in R:
                    per_seed[r["seed"]].append(float(r[col]))
                    per_id[r["id"]].append(float(r[col]))
                v = [np.mean(x) for x in per_seed.values()]
                d[col] = float(np.mean(v))
                d[col + "_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
                sent[(cond, k, col)] = np.array([np.mean(per_id[i]) for i in ids])
            nwd, ncov = sum(int(r["n_words"]) for r in R), sum(int(r["n_covered"]) for r in R)
            Rk = [r for r in R if int(r["n_correct"]) >= 0]
            d["coverage"] = ncov / nwd
            d["precision"] = sum(int(r["n_correct"]) for r in Rk) / max(1, sum(int(r["n_covered"]) for r in Rk))
            out.append(d)
    tests = []
    rng = np.random.default_rng(2027)
    for k in KS[lang]:
        for a, b in (("other", "same_nomap"), ("other", "same"), ("same_nomap", "same")):
            x, y = sent[(a, k, "mer_hybrid")], sent[(b, k, "mer_hybrid")]
            ba, bb = paired_boot(x, y, rng)
            lo, hi, p = summarise(bb - ba)
            tests.append(dict(lang=lang, k=k, a=a, b=b, mer_a=float(x.mean()), mer_b=float(y.mean()), delta=float(y.mean() - x.mean()),
                              ci_lo=lo, ci_hi=hi, p=p, n_better=int(np.sum(y < x)), n_worse=int(np.sum(y > x))))
    return out, tests


def main():
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(DRAFT)
    allrows, alltests, md = [], [], []
    for lang in ("tsu", "ami"):
        info = run_lang(lang, train, dev, draft)
        rows, tests = summarise_lang(lang, info)
        allrows += rows
        alltests += tests
        pg = np.mean([sent_mer(draft[r["id"]]["glosses"], r["glosses"]) for r in dev if r["lang"] == lang])
        by = {(r["refs"], r["k"]): r for r in rows}
        md += [f'\n**{NAMES[lang]}** ({info["n_dev"]} dev sentences, {info["words_dev"]:.1f} words each; {info["n_other"]} '
               f'other-annotator rows, {info["words_other"]:.1f} words each). Raw draft {f3(pg)}; draft through the pipeline with '
               f'no references {f3(by[("none", 0)]["mer_hybrid"])}.\n',
               "| k | other: hybrid | same, no learned map: hybrid | same: hybrid | other: lex. only | same: lex. only | "
               "coverage other / same | precision other / same | same(no map) - other [95% CI], p |",
               "|---|---|---|---|---|---|---|---|---|"]
        cell = lambda r, c: f3(r[c]) + (f' ± {f3(r[c + "_sd"])}' if r[c + "_sd"] > 0 else "")
        tb = {(t["k"], t["a"], t["b"]): t for t in tests}
        for k in KS[lang]:
            o, sn, s = by[("other", k)], by[("same_nomap", k)], by[("same", k)]
            t = tb[(k, "other", "same_nomap")]
            md.append(f'| {k} | {cell(o, "mer_hybrid")} | {cell(sn, "mer_hybrid")} | {cell(s, "mer_hybrid")} | {cell(o, "mer_lexonly")} | '
                      f'{cell(s, "mer_lexonly")} | {o["coverage"]:.2f} / {s["coverage"]:.2f} | {o["precision"]:.2f} / {s["precision"]:.2f} | '
                      f'{s3(t["delta"])} [{s3(t["ci_lo"])}, {s3(t["ci_hi"])}], p {"<.001" if t["p"] < .001 else f3(t["p"])} |')
        o = by[("other", info["n_other"])]
        md.append(f'| all other ({info["n_other"]}) | {cell(o, "mer_hybrid")} | | | {cell(o, "mer_lexonly")} | | {o["coverage"]:.2f} / - | {o["precision"]:.2f} / - | |')
    for name, rows in (("exp2_annotator.csv", allrows), ("exp2_tests.csv", alltests)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    (OUT / "exp2_table.md").write_text("\n".join(md) + "\n")
    by = {(r["lang"], r["refs"], r["k"]): r for r in allrows}
    L = ["% requires booktabs.  Generated by fm27/robustness/exp2_annotator.py", "\\begin{table}[t]", "\\centering", "\\footnotesize",
         "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}r rrr rr@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Tsou} & \\multicolumn{2}{c}{Amis} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(l){5-6}",
         "$k$ & other & same & cov. & other & same \\\\", "\\midrule",
         f'0 & \\multicolumn{{2}}{{c}}{{{f3(by[("tsu", "none", 0)]["mer_hybrid"])}}} & & \\multicolumn{{2}}{{c}}{{{f3(by[("ami", "none", 0)]["mer_hybrid"])}}} \\\\']
    for k in sorted(set(KS["tsu"]) | set(KS["ami"])):
        c = []
        for lang in ("tsu", "ami"):
            if k in KS[lang]:
                o, s = by[(lang, "other", k)], by[(lang, "same", k)]
                c += [f3(o["mer_hybrid"]), f3(s["mer_hybrid"])]
                if lang == "tsu":
                    c.append(f'{o["coverage"]:.2f}/{s["coverage"]:.2f}'.replace("0.", "."))
            else:
                c += ["", ""] + ([""] if lang == "tsu" else [])
        L.append(f"{k} & " + " & ".join(c) + " \\\\")
    L += [f'all other & {f3(by[("tsu", "other", 177)]["mer_hybrid"])} & & {by[("tsu", "other", 177)]["coverage"]:.2f} & {f3(by[("ami", "other", 18)]["mer_hybrid"])} & \\\\'.replace("0.", "."),
          "\\bottomrule", "\\end{tabular}",
          "\\caption{Same- versus other-annotator references at matched size: development MER of the Core hybrid when "
          "each sentence is glossed from $k$ sentences of the same annotator (the other development sentences) or from "
          "$k$ sentences of the same language glossed by others (GlossLM rows; 177 for Tsou, 18 for Amis). cov.: share of "
          "word tokens found in the reference lexicon (other/same). Mean over 20 random draws.}",
          "\\label{tab:same-other}", "\\end{table}"]
    (OUT / "exp2_table.tex").write_text("\n".join(L) + "\n")
    print("\n".join(md))
    for t in alltests:
        print(t)


if __name__ == "__main__":
    main()
