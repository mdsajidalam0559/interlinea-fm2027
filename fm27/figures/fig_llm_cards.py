"""fig_llm_cards: LLM language-card ablation on the four low-resource surprise languages, against the Core system.

Bar heights: results/llm_new_languages.json (no card / generic card / full card) and results/presets_dev.json (Core).
Error bars (Amis, Tsou only): percentile 95% CI of the mean from the prediction files preds/llm_sent_dev_{nocard,
generic,v1cards}.jsonl and paper/analysis_extra/preds_best_dev.jsonl, scored against data/dev.jsonl; the per-file means
are asserted to match the stored results.  n per language comes from results/data_sizes.json.

  python fm27/figures/fig_llm_cards.py   ->  paper/novelty_extra/fig_llm_cards.{pdf,png}
"""
import numpy as np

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
    (C.OUT / "fig_llm_cards_paired.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def main():
    plt = C.setup()
    res = C.read_json(C.RES / "llm_new_languages.json")
    core = C.read_json(C.RES / "presets_dev.json")["best"]
    n = {l: v["dev"] for l, v in C.read_json(C.RES / "data_sizes.json").items()}
    gold = C.dev_gold(LANGS)
    series = [("Core (no LLM)", {l: core[l] for l in LANGS}, C.AX / "preds_best_dev.jsonl", C.C_CORE, None, C.C_INK),
              ("LLM, no card", res["no_cards"], C.PREDS / "llm_sent_dev_nocard.jsonl", C.C_LLM_L, None, C.C_INK),
              ("LLM, generic card", res["generic_cards"], C.PREDS / "llm_sent_dev_generic.jsonl", C.C_LLM, None, C.C_INK),
              ("LLM, full card (optimistic: card saw the held-out sentence)", res["v1cards_full"],
               C.PREDS / "llm_sent_dev_v1cards.jsonl", "#ffffff", "////", C.C_LLM)]
    fig, ax = plt.subplots(figsize=(3.03, 2.3))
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
            ax.bar(x, y, w * 0.9, color=col, edgecolor=ec, lw=0.5 if hatch else 0.3, hatch=hatch, zorder=2)
            top = y
            if n[l] > 2:
                lo, hi = C.boot_ci(per[l])
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=C.C_INK, lw=0.6, capsize=1.3, capthick=0.6, zorder=4)
                top = hi
            ax.text(x, top + 0.02, f"{y:.2f}".lstrip("0"), ha="center", va="bottom", rotation=90, fontsize=C.FS, color=C.C_INK)
    paired(allper, [s[0] for s in series], n)
    ax.set_xticks(range(len(LANGS)))
    ax.set_xticklabels([f"{C.NAMES[l]}\n$n{{=}}{n[l]}$" for l in LANGS])
    ax.axvline(1.5, color="#999999", lw=0.4, ls=(0, (2, 2)))
    ax.text(2.5, 0.985, "two sentences each:\nanecdotal", ha="center", va="top", fontsize=C.FS, style="italic", color="#444444")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("dev MER, leave-one-sentence-out", labelpad=2)
    ax.grid(axis="y", lw=0.3, color="#dddddd", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=2)
    from matplotlib.patches import Patch
    h = [Patch(fc=c, ec=e, lw=0.5 if ht else 0.3, hatch=ht, label=lab) for lab, _v, _p, c, ht, e in series]
    h[3].set_label("LLM, full card (optimistic)")
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, handlelength=1.3, handleheight=0.8,
               columnspacing=1.0, labelspacing=0.25, borderaxespad=0.1)
    fig.subplots_adjust(left=0.135, right=0.995, top=0.85, bottom=0.14)
    C.save(fig, "fig_llm_cards")


if __name__ == "__main__":
    main()
