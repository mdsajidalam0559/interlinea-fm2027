"""fig_llm_cards_pro (unified style, acl_style.py; data sources identical to fig_llm_cards.py): LLM language-card ablation on the four low-resource surprise languages, against the Core system.

Bar heights: results/llm_new_languages.json (no card / generic card / full card) and results/presets_dev.json (Core).
Error bars (Amis, Tsou only): percentile 95% CI of the mean from the prediction files preds/llm_sent_dev_{nocard,
generic,v1cards}.jsonl and paper/analysis_extra/preds_best_dev.jsonl, scored against data/dev.jsonl; the per-file means
are asserted to match the stored results.  n per language comes from results/data_sizes.json.

  python fm27/figures/fig_llm_cards_pro.py   ->  paper/figures_pro/fig_llm_cards_pro.{pdf,png} (+ fig_llm_cards_paired.csv)
"""
import numpy as np

import acl_style as S
import common as C

LANGS = ["ami", "tsu", "eve", "ckb"]


def paired(allper, labs, n, n_boot=10000, seed=2027):
    """Paired sentence-level bootstrap of every LLM variant against Core -> fig_llm_cards_paired.csv
    (delta = LLM - Core; two-sided p with add-one smoothing, as fm27/analysis/significance.py)."""
    rng = np.random.default_rng(seed)
    rows = ["comparison,lang,n,mer_core,mer_llm,delta,ci_lo,ci_hi,p,n_better,n_worse"]
    for lab in labs[1:]:
        for l in ("ami", "tsu"):
            a, b = np.array(allper[labs[0]][l]), np.array(allper[lab][l])
            d = b - a
            m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
            p = 2 * min(((m <= 0).sum() + 1) / (n_boot + 1), ((m >= 0).sum() + 1) / (n_boot + 1))
            rows.append(f'"{lab.split(" (")[0]} vs Core",{l},{n[l]},{a.mean():.4f},{b.mean():.4f},{d.mean():+.4f},'
                        f"{np.percentile(m, 2.5):+.4f},{np.percentile(m, 97.5):+.4f},{min(p, 1):.4f},{(d < 0).sum()},{(d > 0).sum()}")
    (S.OUT / "fig_llm_cards_paired.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def main():
    plt = S.setup()
    res = C.read_json(C.RES / "llm_new_languages.json")
    core = C.read_json(C.RES / "presets_dev.json")["best"]
    n = {l: v["dev"] for l, v in C.read_json(C.RES / "data_sizes.json").items()}
    gold = C.dev_gold(LANGS)
    # (label, stored values, prediction file, fill, hatch, outline)
    series = [("Core (no LLM)", {l: core[l] for l in LANGS}, C.AX / "preds_best_dev.jsonl", S.CORE, None, S.INK),
              ("LLM, no card", res["no_cards"], C.PREDS / "llm_sent_dev_nocard.jsonl", S.LLM_L, None, S.INK),
              ("LLM, generic card", res["generic_cards"], C.PREDS / "llm_sent_dev_generic.jsonl", S.LLM, None, S.INK),
              ("LLM, full card (optimistic)", res["v1cards_full"], C.PREDS / "llm_sent_dev_v1cards.jsonl", "#ffffff",
               S.HATCH, S.LLM)]
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.45))
    w = 0.2
    allper = {}
    for bi, (lab, vals, pfile, col, hatch, ec) in enumerate(series):
        per = {l: [] for l in LANGS}
        for r in C.read_jsonl(pfile):
            if r["id"] in gold:
                per[gold[r["id"]]["lang"]].append(C.sentence_mer(r["glosses"], gold[r["id"]]["glosses"]))
        allper[lab] = per
        for gi, l in enumerate(LANGS):
            assert len(per[l]) == n[l] and abs(np.mean(per[l]) - vals[l]) < 2e-3, (lab, l, np.mean(per[l]), vals[l])
            x, y = gi + (bi - 1.5) * w, vals[l]
            ax.bar(x, y, w * 0.9, color=col, edgecolor=ec, lw=0.6 if hatch else 0.4, hatch=hatch, zorder=2)
            top = y
            if n[l] > 2:
                lo, hi = C.boot_ci(per[l])
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=S.INK, lw=0.7, capsize=1.5, capthick=0.7, zorder=4)
                top = hi
            ax.text(x, top + 0.02, S.fmt(y), ha="center", va="bottom", rotation=90, fontsize=S.FS_MIN)
    paired(allper, [s[0] for s in series], n)
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([f"{C.NAMES[l]}\n$n{{=}}{n[l]}$" for l in LANGS])
    ax.axvline(1.5, color=S.GREY, lw=0.6, ls=S.DASH)
    ax.text(2.5, 1.07, "two sentences each: anecdotal", ha="center", va="top", fontsize=S.FS_MIN, style="italic",
            color=S.GREY_D)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("development MER (leave-one-out)")
    S.ygrid(ax)
    ax.tick_params(axis="x", length=0, pad=3)
    from matplotlib.patches import Patch
    h = [Patch(fc=c, ec=e, lw=0.6 if ht else 0.4, hatch=ht, label=lab) for lab, _v, _p, c, ht, e in series]
    S.legend_above(fig, h, ncol=2, columnspacing=1.0)
    fig.subplots_adjust(left=0.15, right=0.995, top=0.85, bottom=0.135)
    S.save(fig, "fig_llm_cards_pro")


if __name__ == "__main__":
    main()
