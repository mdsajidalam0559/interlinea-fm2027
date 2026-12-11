"""fig_main_results_pro: per-language development MER, off-the-shelf draft vs Core vs LLM branch, both tracks
(unified style, acl_style.py; revision of fig_main_results.py).

Core = the UNIFORM preset (one rule per track, no Ainu exception), the main system.  The Ainu-exempted preset "best"
is not drawn.  Under the uniform preset Core is worse than the draft on Ainu (.101 vs .088); the figure shows that.

Inputs: paper/analysis_extra/sentence_mer.csv (per-sentence MER of the draft, column mer_pg, written by
fm27/analysis/make_preds.py), preds/uniform_dev.jsonl (Core, uniform preset) and preds/llm_sent_dev_generic.jsonl
(LLM, generic cards), both scored per sentence against data/dev.jsonl; results/presets_dev.json["uniform"] and
results/llm_new_languages.json (cross-checks only).  No number is typed in.
Error bars: percentile 95% CI of the mean, 10,000 sentence-level resamples (track averages resample within language).
No interval is drawn for n = 2 (Even, Mukri Kurdish).

  python fm27/figures/fig_main_results_pro.py   ->  paper/figures_pro/fig_main_results_pro.{pdf,png}
"""
from collections import defaultdict

import numpy as np

import acl_style as S
import common as C

LLM_LANGS = ["ami", "tsu", "eve", "ckb"]
CORE_PRESET, CORE_PREDS = "uniform", "uniform_dev.jsonl"   # main system: one rule per track, no Ainu exception


def main():
    plt = S.setup()
    pg, core, lang_of = defaultdict(list), defaultdict(list), {}
    ids = defaultdict(list)
    for r in C.read_csv(C.AX / "sentence_mer.csv"):
        pg[r["lang"]].append(float(r["mer_pg"]))
        ids[r["lang"]].append(r["id"])
        lang_of[r["id"]] = r["lang"]
    gold = C.dev_gold(C.EXISTING + C.NEW)
    core_pred = {r["id"]: r["glosses"] for r in C.read_jsonl(C.PREDS / CORE_PREDS)}
    core = {l: [C.sentence_mer(core_pred[i], gold[i]["glosses"]) for i in ids[l]] for l in C.EXISTING + C.NEW}
    llm_pred = {r["id"]: r["glosses"] for r in C.read_jsonl(C.PREDS / "llm_sent_dev_generic.jsonl")}
    llm = {l: [C.sentence_mer(llm_pred[i], gold[i]["glosses"]) for i in ids[l]] for l in LLM_LANGS}

    # cross-checks against the stored result files
    presets = C.read_json(C.RES / "presets_dev.json")[CORE_PRESET]
    stored = C.read_json(C.RES / "llm_new_languages.json")["generic_cards"]
    for l in C.EXISTING + C.NEW:
        assert abs(np.mean(core[l]) - presets[l]) < 2e-3, (l, np.mean(core[l]), presets[l])
    for t, langs in (("AVG_existing", C.EXISTING), ("AVG_new", C.NEW)):
        assert abs(np.mean([np.mean(core[l]) for l in langs]) - presets[t]) < 2e-3, t
    for l in LLM_LANGS:
        assert abs(np.mean(llm[l]) - stored[l]) < 2e-3, (l, np.mean(llm[l]), stored[l])

    fig, axes = plt.subplots(1, 2, figsize=(S.TEXT_W, 2.3), sharey=True, gridspec_kw={"wspace": 0.04})
    w = 0.27
    for ax, langs, title in ((axes[0], C.EXISTING, "existing_set"), (axes[1], C.NEW, "new_set")):
        third = {l: (llm[l] if l in llm else core[l]) for l in langs}
        labels, n_third = [], any(l in llm for l in langs)
        for gi, l in enumerate(langs + ["avg"]):
            x0 = gi + (0.25 if l == "avg" else 0)
            bars = [(pg, S.DRAFT, None), (core, S.CORE, None)]
            if n_third and (l in llm or l == "avg"):
                bars.append((third, S.LLM, S.HATCH))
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
                S.bar(ax, x, y, w * 0.9, col, hatch)
                if hi > lo:
                    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=S.INK, lw=0.7, capsize=1.5, capthick=0.7, zorder=4)
                ax.text(x, max(hi, y) + 0.022, S.fmt(y), ha="center", va="bottom", fontsize=S.FS_MIN, rotation=90)
            n = sum(len(pg[m]) for m in langs) if l == "avg" else len(pg[l])
            star = "$^\\circ$" if l in LLM_LANGS else ""
            labels.append(("Track avg." if l == "avg" else C.NAMES[l] + star) + f"\n$n{{=}}{n:,}$".replace(",", "{,}"))
        ax.set_xticks([i + (0.25 if i == len(langs) else 0) for i in range(len(langs) + 1)])
        ax.set_xticklabels(labels)
        ax.axvline(len(langs) - 0.38, color=S.GREY, lw=0.6, ls=S.DASH)
        ax.set_title(title, pad=3, family="monospace", fontsize=S.FS_TICK)
        S.ygrid(ax)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.set_xlim(-0.55, len(langs) + 0.8)
    axes[0].set_ylim(0, 1.16)
    axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("development MER (lower is better)")
    pass  # boxed style: keep all spines  (was: axes[1].spines["left"].set_visible(False))
    axes[1].tick_params(axis="y", length=0)
    h = [S.patch(S.DRAFT, "Draft (PolyGloss, off the shelf)"), S.patch(S.CORE, "Core (training-free)"),
         S.patch(S.LLM, "LLM branch, generic cards (leak-free)", S.HATCH)]
    S.legend_above(fig, h, ncol=3, columnspacing=2.0)
    fig.subplots_adjust(left=0.066, right=0.998, top=0.84, bottom=0.155)
    S.save(fig, "fig_main_results_pro")


if __name__ == "__main__":
    main()
