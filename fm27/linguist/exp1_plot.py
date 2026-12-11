"""Figure for experiment 1 (python fm27/linguist/exp1_sequential.py plot) -> paper/linguist_extra/fig_sequential.{pdf,png}

Top row: Amis and Tsou, sentence MER against the number of previously glossed sentences of the same story (the
linguist's own); draft vs Core (seq_train = submitted configuration), bold line = running mean of Core, dotted
horizontal line = leave-one-out mean of Core on the same sentences.
Bottom: known-convention languages with ONLY the linguist's own sentences as references (seq_notrain): cumulative
morpheme edits saved by post-editing Core instead of the raw draft (negative = Core costs extra edits).
"""
import numpy as np

from lcommon import OUT, read_csv, style


def main():
    S = style()
    plt = S.setup()
    raw = read_csv(OUT / "exp1_raw.csv")
    by = {}
    for r in raw:
        by.setdefault((r["lang"], r["cond"]), []).append(r)
    for v in by.values():
        v.sort(key=lambda r: int(r["i"]))
    fig = plt.figure(figsize=(S.COL_W, 3.35))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], left=0.135, right=0.985, top=0.855, bottom=0.11,
                          hspace=0.5, wspace=0.12)
    for col, lang in enumerate(("ami", "tsu")):
        ax = fig.add_subplot(gs[0, col])
        v = by[(lang, "seq_train")]
        x = np.arange(len(v))
        d = np.array([float(r["mer_draft"]) for r in v])
        c = np.array([float(r["mer_core"]) for r in v])
        loo = np.mean([float(r["mer_core"]) for r in by[(lang, "loo_train")]])
        ax.plot(x, d, color=S.DRAFT_D, lw=0.8, ls=S.DASH, marker="^", ms=2.6, zorder=3)
        ax.plot(x, c, color=S.CORE_L, lw=0.7, marker="o", ms=2.6, mfc=S.CORE, zorder=4)
        ax.plot(x, np.cumsum(c) / (x + 1), color=S.CORE, lw=1.6, zorder=5)
        ax.axhline(loo, color=S.REF, lw=S.LW_REF, ls=(0, (1, 1.5)), zorder=2)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xlim(-0.6, len(v) - 0.4)
        ax.set_xticks([0, 3, 6, 9] if lang == "ami" else [0, 5, 10, 15])
        ax.set_title(f"{S.NAMES[lang]} ($n{{=}}{len(v)}$)", pad=3)
        S.ygrid(ax)
        if col == 0:
            ax.set_ylabel("sentence MER")
        else:
            ax.set_yticklabels([])
    fig.text(0.56, 0.497, "previously glossed sentences of the story", ha="center", va="center", fontsize=S.FS)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=S.DRAFT_D, lw=0.8, ls=S.DASH, marker="^", ms=2.8, label="draft"),
         Line2D([], [], color=S.CORE_L, lw=0.7, marker="o", ms=2.8, mfc=S.CORE, label="Core"),
         Line2D([], [], color=S.CORE, lw=1.6, label="Core, running mean"),
         Line2D([], [], color=S.REF, lw=S.LW_REF, ls=(0, (1, 1.5)), label="Core, leave-one-out mean")]
    S.legend_above(fig, [h[0], h[2], h[1], h[3]], 2, fontsize=S.FS_TICK, columnspacing=0.9)

    ax = fig.add_subplot(gs[1, :])
    ends = []
    for (colour, marker, ls), lang in zip(S.LANG_CYCLE, ("git", "lez", "ntu", "nyb", "ain", "jya")):
        v = by[(lang, "seq_notrain")]
        y = np.cumsum([int(r["edits_draft"]) - int(r["edits_core"]) for r in v])
        x = np.arange(1, len(v) + 1)
        ax.plot(x, y, color=colour, ls=ls, lw=S.LW, zorder=3)
        ax.plot(x[-1], y[-1], color=colour, marker=marker, ms=S.MS, zorder=4)
        ends.append([lang, x[-1], y[-1], colour])
    ax.axhline(0, color=S.REF, lw=S.LW_REF, ls=S.DASH, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(1, 2600)
    ax.set_xticks([1, 10, 100, 720])
    ax.set_xticklabels(["1", "10", "100", "720"])
    import matplotlib.ticker as mt
    ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.set_ylim(-185, 62)
    ax.set_yticks([-150, -100, -50, 0, 50])
    ax.set_yticklabels(["−150", "−100", "−50", "0", "50"])
    # direct labels, nudged apart
    off = {"git": (1.12, 4, "left"), "lez": (1.12, 16, "left"), "ntu": (1.12, 14, "left"), "nyb": (1.12, -4, "left"),
           "ain": (0.8, -14, "right"), "jya": (1.12, 0, "left")}
    for lang, xe, ye, colour in ends:
        fx, dy, ha = off[lang]
        ax.text(xe * fx, ye + dy, S.NAMES[lang], color=colour, fontsize=S.FS_MIN, va="center", ha=ha)
    ax.set_xlabel("own sentences glossed so far (no other references)")
    ax.set_ylabel("edits saved vs. draft")
    S.ygrid(ax)
    S.save(fig, "fig_sequential", out=OUT)


if __name__ == "__main__":
    main()
