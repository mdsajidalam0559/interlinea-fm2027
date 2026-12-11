"""Experiments 3 and 4: paired sentence bootstraps (10,000 resamples) for two fragile headline numbers.

  python fm27/robustness/exp34_significance.py     -> exp34_sentence_mer.csv, exp3_nyangbo.csv, exp4_train_only.csv,
                                                      exp34_table.md, exp34_table.tex            (about 3 min)

Exp 3  Nyangbo de-duplication.  Development sentences are split by whether their normalised transcription
       (lower-cased, letters and digits only) also occurs among the Nyangbo training rows.  Core vs draft, paired
       bootstrap inside each stratum.  Core is scored both ways: leave-one-out with the other dev sentences as
       references (paper) and with train-only references.
Exp 4  Core with train-only references (the dev set is removed from the lexicons entirely) vs the draft, per
       existing_set language (+ Japhug), and the existing_set track average (stratified: every language resampled
       separately, track = unweighted mean of language MERs), same statistics as fm27/analysis/significance.py.
delta = MER(Core) - MER(draft); negative = Core better.  p = two-sided bootstrap p, add-one smoothing.
"""
import csv
from collections import defaultdict

from rcommon import DRAFT, NAMES, OUT, ROOT, B, f3, load, mc, norm_tr, np, paired_boot, predict, s3, sent_mer, summarise

LANGS = ["git", "ain", "lez", "ntu", "nyb", "jya"]
EXISTING = LANGS[:5]


def sentence_scores():
    p = OUT / "exp34_sentence_mer.csv"
    if p.exists():
        return list(csv.DictReader(open(p)))
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(DRAFT)
    seen = defaultdict(set)
    for r in train:
        seen[r["lang"]].add(norm_tr(r["transcription"]))
    rows = []
    for lang in LANGS:
        cfg = mc.lang_cfg(lang, "best")
        D = [r for r in dev if r["lang"] == lang]
        st_loo = mc.LangState(lang, train, dev, draft, cfg)
        st_tr = mc.LangState(lang, train, dev, draft, cfg, use_dev=False)
        for r in D:
            d = draft.get(r["id"], {"glosses": ""})
            st_loo.hold(r)
            g_loo = predict(st_loo, r, d, cfg)
            st_loo.release()
            rows.append(dict(id=r["id"], lang=lang, in_train=int(norm_tr(r["transcription"]) in seen[lang]),
                             mer_pg=f'{sent_mer(d["glosses"], r["glosses"]):.6f}',
                             mer_core_loo=f'{sent_mer(g_loo, r["glosses"]):.6f}',
                             mer_core_train_only=f'{sent_mer(predict(st_tr, r, d, cfg), r["glosses"]):.6f}'))
        print(lang, "scored", flush=True)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def stat(a, b, rng):
    ba, bb = paired_boot(a, b, rng)
    lo, hi, p = summarise(bb - ba)
    return dict(n=len(a), mer_pg=float(np.mean(a)), mer_core=float(np.mean(b)), delta=float(np.mean(b) - np.mean(a)),
                ci_lo=lo, ci_hi=hi, p=p, n_better=int(np.sum(b < a)), n_worse=int(np.sum(b > a))), ba, bb


def write(rows, name):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def pfmt(p):
    return "<.001" if p < 0.001 else f3(p)


def main():
    S = sentence_scores()
    col = lambda rows, c: np.array([float(r[c]) for r in rows])
    md, tex = [], []
    # ---- exp 3
    out3 = []
    rng = np.random.default_rng(2027)
    for lang in ("nyb", "lez", "ntu"):
        for name, sel in (("all", None), ("novel", 0), ("in_train", 1)):
            R = [r for r in S if r["lang"] == lang and (sel is None or int(r["in_train"]) == sel)]
            if len(R) < 5:
                continue
            for refs in ("core_loo", "core_train_only"):
                st, _, _ = stat(col(R, "mer_pg"), col(R, "mer_" + refs), rng)
                out3.append(dict(lang=lang, subset=name, core_refs=refs, **st))
    write(out3, "exp3_nyangbo.csv")
    md += ["**Exp 3. Nyangbo de-duplication** (delta = Core - draft)\n",
           "| language | subset | n | draft | Core refs | Core | delta [95% CI] | p | better / worse |", "|---|---|---|---|---|---|---|---|---|"]
    for r in out3:
        md.append(f'| {NAMES[r["lang"]]} | {r["subset"]} | {r["n"]} | {f3(r["mer_pg"])} | {r["core_refs"][5:]} | {f3(r["mer_core"])} | '
                  f'{s3(r["delta"])} [{s3(r["ci_lo"])}, {s3(r["ci_hi"])}] | {pfmt(r["p"])} | {r["n_better"]} / {r["n_worse"]} |')
    # ---- exp 4
    out4 = []
    for refs in ("core_train_only", "core_loo"):
        rng = np.random.default_rng(2027)
        ba, bb = {}, {}
        for lang in LANGS:
            R = [r for r in S if r["lang"] == lang]
            st, ba[lang], bb[lang] = stat(col(R, "mer_pg"), col(R, "mer_" + refs), rng)
            out4.append(dict(unit=lang, core_refs=refs, **st))
        a = np.mean([np.mean(col([r for r in S if r["lang"] == l], "mer_pg")) for l in EXISTING])
        b = np.mean([np.mean(col([r for r in S if r["lang"] == l], "mer_" + refs)) for l in EXISTING])
        lo, hi, p = summarise(np.mean([bb[l] for l in EXISTING], 0) - np.mean([ba[l] for l in EXISTING], 0))
        by = {r["unit"]: r for r in out4 if r["core_refs"] == refs}
        out4.append(dict(unit="AVG_existing", core_refs=refs, n=sum(by[l]["n"] for l in EXISTING), mer_pg=float(a),
                         mer_core=float(b), delta=float(b - a), ci_lo=lo, ci_hi=hi, p=p,
                         n_better=sum(by[l]["n_better"] for l in EXISTING), n_worse=sum(by[l]["n_worse"] for l in EXISTING)))
    write(out4, "exp4_train_only.csv")
    md += ["", "**Exp 4. Train-only references** (delta = Core - draft)\n",
           "| unit | n | draft | Core refs | Core | delta [95% CI] | p | better / worse |", "|---|---|---|---|---|---|---|---|"]
    for r in out4:
        nm = NAMES.get(r["unit"], "existing_set average")
        md.append(f'| {nm} | {r["n"]} | {f3(r["mer_pg"])} | {r["core_refs"][5:]} | {f3(r["mer_core"])} | '
                  f'{s3(r["delta"])} [{s3(r["ci_lo"])}, {s3(r["ci_hi"])}] | {pfmt(r["p"])} | {r["n_better"]} / {r["n_worse"]} |')
    (OUT / "exp34_table.md").write_text("\n".join(md) + "\n")
    # ---- LaTeX (train-only refs + Nyangbo novel)
    z = lambda x: "$" + s3(x).replace("-", "{-}") + "$"

    def trow(name, r):
        p = "$<$.001" if r["p"] < 0.001 else f3(r["p"])
        star = "\\rlap{$^*$}" if r["p"] < 0.05 else ""
        return f'{name} & {r["n"]} & {f3(r["mer_pg"])} & {f3(r["mer_core"])} & {z(r["delta"])} [{z(r["ci_lo"])}, {z(r["ci_hi"])}] & {p}{star} \\\\'
    tex = ["% requires booktabs.  Generated by fm27/robustness/exp34_significance.py", "\\begin{table}[t]", "\\centering",
           "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lrrrlr@{}}", "\\toprule",
           " & $n$ & Draft & Core & $\\Delta$ [95\\% CI] & $p$ \\\\", "\\midrule"]
    by = {r["unit"]: r for r in out4 if r["core_refs"] == "core_train_only"}
    for l in EXISTING:
        tex.append(trow(NAMES[l], by[l]))
    tex += ["\\addlinespace[2pt]", trow("\\textit{existing avg.}", by["AVG_existing"]), "\\addlinespace[2pt]", trow("Japhug", by["jya"]),
            "\\midrule"]
    b3 = {(r["lang"], r["subset"], r["core_refs"]): r for r in out3}
    tex += [trow("Nyangbo, novel", b3[("nyb", "novel", "core_train_only")]),
            trow("Nyangbo, in train", b3[("nyb", "in_train", "core_train_only")]),
            "\\bottomrule", "\\end{tabular}",
            "\\caption{Core system with train-only references (no development sentence in any lexicon) against the "
            "draft: development MER, paired sentence bootstrap (10{,}000 resamples), two-sided $p$ ($^*$: $p<.05$). "
            "The track average resamples each language separately. Bottom: Nyangbo development sentences whose "
            "transcription does not / does also occur in the training set.}",
            "\\label{tab:train-only}", "\\end{table}"]
    (OUT / "exp34_table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
