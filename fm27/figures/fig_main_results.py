"""fig_main_results: per-language development MER, off-the-shelf PolyGloss vs Core vs Core + LLM, both tracks.

Inputs: paper/analysis_extra/sentence_mer.csv (per-sentence MER of PolyGloss and Core, written by
fm27/analysis/make_preds.py), preds/llm_sent_dev_generic.jsonl (LLM, generic cards) + data/dev.jsonl gold,
results/presets_dev.json and results/llm_new_languages.json (cross-checks only).  No number is typed in.
Error bars: percentile 95% CI of the mean, 10,000 sentence-level resamples (track averages resample within language).
No interval is drawn for n = 2 (Even, Mukri Kurdish).

  python fm27/figures/fig_main_results.py   ->  paper/novelty_extra/fig_main_results.{pdf,png}
"""
from collections import defaultdict

import numpy as np

import common as C

LLM_LANGS = ["ami", "tsu", "eve", "ckb"]


def main():
    plt = C.setup()
    pg, core = defaultdict(list), defaultdict(list)
    ids = defaultdict(list)
    for r in C.read_csv(C.AX / "sentence_mer.csv"):
        pg[r["lang"]].append(float(r["mer_pg"]))
        core[r["lang"]].append(float(r["mer_best"]))
        ids[r["lang"]].append(r["id"])
    gold = C.dev_gold(LLM_LANGS)
    llm_pred = {r["id"]: r["glosses"] for r in C.read_jsonl(C.PREDS / "llm_sent_dev_generic.jsonl")}
    llm = {l: [C.sentence_mer(llm_pred[i], gold[i]["glosses"]) for i in ids[l]] for l in LLM_LANGS}

    # cross-checks against the stored result files
    presets = C.read_json(C.RES / "presets_dev.json")["best"]
    stored = C.read_json(C.RES / "llm_new_languages.json")["generic_cards"]
    for l in C.EXISTING + C.NEW:
        assert abs(np.mean(core[l]) - presets[l]) < 2e-3, (l, np.mean(core[l]), presets[l])
    for l in LLM_LANGS:
        assert abs(np.mean(llm[l]) - stored[l]) < 2e-3, (l, np.mean(llm[l]), stored[l])

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.05), sharey=True, gridspec_kw={"wspace": 0.04})
    w = 0.26
    for ax, langs, title in ((axes[0], C.EXISTING, "existing_set"), (axes[1], C.NEW, "new_set")):
        series = [("PolyGloss, off the shelf", pg, C.C_PG, None), ("Core (training-free)", core, C.C_CORE, None)]
        third = {l: (llm[l] if l in llm else core[l]) for l in langs}
        labels, n_third = [], any(l in llm for l in langs)
        for gi, l in enumerate(langs + ["avg"]):
            x0 = gi + (0.25 if l == "avg" else 0)
            bars = [(pg, C.C_PG, None), (core, C.C_CORE, None)]
            if n_third and (l in llm or l == "avg"):
                bars.append((third, C.C_LLM, "////"))
            k = len(bars)
            for bi, (src, col, hatch) in enumerate(bars):
                x = x0 + (bi - (k - 1) / 2) * w
                if l == "avg":
                    per = [src[m] for m in langs]
                    y = float(np.mean([np.mean(v) for v in per]))
                    lo, hi = C.boot_track_ci(per)
                else:
                    y = float(np.mean(src[l]))
                    lo, hi = C.boot_ci(src[l]) if len(src[l]) > 2 else (y, y)
                ax.bar(x, y, w * 0.92, color=col, edgecolor=C.C_INK if hatch is None else "white", lw=0.3 if hatch is None else 0,
                       hatch=hatch, zorder=2)
                if hatch:
                    ax.bar(x, y, w * 0.92, color="none", edgecolor=C.C_INK, lw=0.3, zorder=3)
                if hi > lo:
                    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=C.C_INK, lw=0.6, capsize=1.3, capthick=0.6, zorder=4)
                ax.text(x, max(hi, y) + 0.022, f"{y:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=C.FS, rotation=90,
                        color=C.C_INK)
            n = sum(len(pg[m]) for m in langs) if l == "avg" else len(pg[l])
            star = "$^\\circ$" if l in LLM_LANGS else ""
            labels.append(("Track avg." if l == "avg" else C.NAMES[l] + star) + f"\n$n{{=}}{n}$")
        ax.set_xticks([i + (0.25 if i == len(langs) else 0) for i in range(len(langs) + 1)])
        ax.set_xticklabels(labels)
        ax.axvline(len(langs) - 0.38, color="#999999", lw=0.4, ls=(0, (2, 2)))
        ax.set_title(title, fontsize=C.FS + 0.5, pad=3, family="monospace")
        ax.grid(axis="y", lw=0.3, color="#dddddd", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.55, len(langs) + 0.8)
    axes[0].set_ylim(0, 1.16)
    axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("development MER (lower is better)")
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    h = [Patch(fc=C.C_PG, ec=C.C_INK, lw=0.3, label="PolyGloss, off the shelf"),
         Patch(fc=C.C_CORE, ec=C.C_INK, lw=0.3, label="Core (training-free)"),
         Patch(fc=C.C_LLM, ec="white", lw=0, hatch="////", label="Core + LLM, generic cards (leak-free)")]
    axes[0].legend(handles=h, loc="upper right", frameon=False, handlelength=1.4, handleheight=0.9, labelspacing=0.3,
                   borderaxespad=0.2)
    fig.subplots_adjust(left=0.062, right=0.998, top=0.92, bottom=0.17)
    C.save(fig, "fig_main_results")


if __name__ == "__main__":
    main()
