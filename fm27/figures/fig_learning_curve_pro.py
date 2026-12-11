"""fig_learning_curve_pro: revised learning-curve figures (fixes REVIEW2 issues 57 and 58).

Input: paper/analysis_extra/learning_curve.csv only (written by fm27/analysis/learning_curve.py plot); nothing typed in.

  python fm27/figures/fig_learning_curve_pro.py [--japhug jya|jya_unseen|jya_seen] [--no-gitksan]
      -> paper/figures_pro/learning_curve_pro.{pdf,png}          body figure, single column, one panel
      -> paper/figures_pro/learning_curve_split_pro.{pdf,png}    alternative body figure, two panels
      -> paper/figures_pro/learning_curve_panels_pro.{pdf,png}   appendix, one panel per language

learning_curve_pro is a drop-in replacement of paper/figs/learning_curve_main.pdf (paper/figs/make_learning_curve.py):
same data, same eight curves (Japhug = all development sentences), same axes (MER of Core relative to the draft
against k on a symmetric-log axis), same convention solid = no same-source training split / dashed = same-source
training split, same +-1 s.d. bands.  Differences: four hues plus neutral grey instead of eight hues (every line still
has its own marker), palette and type sizes of acl_style.py (nothing below 7 pt at print size), y label not clipped.

learning_curve_split_pro shows the same curves in two panels:
  (a) languages without a same-source training split (Amis, Tsou): absolute development MER of Core against k, with one
      dashed horizontal line per language for the off-the-shelf draft; lines are labelled directly.
  (b) languages with a same-source training split: MER relative to the draft (the per-language draft line is 1.0).
learning_curve_panels_pro: absolute MER per language, Core and lexicon only, dashed line = draft of that language.
Bands: mean +- 1 s.d. over random draws (20 per sentence for Amis/Tsou, 3 elsewhere).
"""
import argparse
import csv

import acl_style as S

CSV = S.ROOT / "paper/analysis_extra/learning_curve.csv"


def load():
    rows = []
    with open(CSV, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            r["k"], r["mer_mean"], r["mer_sd"] = int(r["k"]), float(r["mer_mean"]), float(r["mer_sd"])
            r["n_eval"], r["n_seeds"] = int(r["n_eval"]), int(r["n_seeds"])
            rows.append(r)
    return rows


def series(rows, es, system):
    v = sorted((r["k"], r["mer_mean"], r["mer_sd"]) for r in rows if r["eval_set"] == es and r["system"] == system)
    return [x[0] for x in v], [x[1] for x in v], [x[2] for x in v]


def draft(rows, es):
    return next(r["mer_mean"] for r in rows if r["eval_set"] == es and r["system"] == "pg_zero_shot")


def klabel(t):
    return f"{t:,}"


def symlog(ax, linthresh, kmax, ticks, pad=1.25):
    import matplotlib.ticker as mt
    ax.set_xscale("symlog", linthresh=linthresh, linscale=0.4)
    ax.set_xlim(-0.16 * linthresh, kmax * pad)
    ax.set_xticks(ticks)
    ax.set_xticklabels([klabel(t) for t in ticks])
    ax.xaxis.set_minor_locator(mt.NullLocator())


def band(ax, k, y, sd, colour, scale=1.0):
    ax.fill_between(k, [(a - b) / scale for a, b in zip(y, sd)], [(a + b) / scale for a, b in zip(y, sd)],
                    color=colour, alpha=0.18, lw=0, zorder=2)


# (eval_set, label, colour, marker, same-source training split?)  -- solid = no split, dashed = split
SINGLE = [("ami", "Amis", S.CORE, "o", False), ("tsu", "Tsou", S.LLM, "s", False),
          ("git", "Gitksan", S.DRAFT_D, "X", True), ("lez", "Lezgi", S.CORE, "^", True),
          ("ntu", "Natugu", S.DRAFT_D, "v", True), ("nyb", "Nyangbo", S.LLM, "D", True),
          ("jya", "Japhug", S.INK, "P", True), ("ain", "Ainu", S.GREY_D, "*", True)]
DASHED = (0, (4, 1.5))


def single_figure(plt, rows, japhug, gitksan):
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.75))
    for es, lab, col, mk, split in SINGLE:
        if es == "git" and not gitksan:
            continue
        es = japhug if es == "jya" else es
        k, y, sd = series(rows, es, "hybrid")
        if len(k) < 2:          # no curve (Ainu: no same-source training rows in the permitted data)
            continue
        z = draft(rows, es)
        band(ax, k, y, sd, col, scale=z)
        ax.plot(k, [v / z for v in y], color=col, marker=mk, ls=DASHED if split else "-", label=lab, zorder=3,
                ms=S.MS + (1.3 if mk in "*PX" else 0.3 if mk in "^v" else 0))
    ax.axhline(1.0, color=S.REF, lw=S.LW_REF, ls=(0, (1, 1.5)), zorder=1)
    ax.text(8200, 0.985, "draft", color=S.REF, ha="right", va="top", fontsize=S.FS_MIN)
    symlog(ax, 1, 6669, [0, 1, 10, 100, 1000], pad=1.35)
    ax.set_ylim(0.3, 1.75)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
    ax.set_xlabel("reference sentences $k$")
    ax.set_ylabel("MER relative to draft")
    S.ygrid(ax)
    S.legend_above(fig, ax.get_legend_handles_labels()[0], ncol=4, fontsize=S.FS_MIN, handlelength=2.4,
                   columnspacing=0.9, handletextpad=0.4)
    fig.subplots_adjust(left=0.14, right=0.985, top=0.855, bottom=0.135)
    S.save(fig, "learning_curve_pro")


def split_figure(plt, rows, japhug, gitksan):
    fig, (a, b) = plt.subplots(2, 1, figsize=(S.COL_W, 4.15), gridspec_kw={"height_ratios": [1, 1.12]})

    # ---- (a) absolute MER, one dashed draft line per language, direct labels
    for es, (col, mk, ls), dy in (("ami", S.LANG_CYCLE[0], -0.075), ("tsu", S.LANG_CYCLE[1], 0.055)):
        k, y, sd = series(rows, es, "hybrid")
        z = draft(rows, es)
        a.axhline(z, color=col, lw=S.LW_REF, ls=S.DASH, zorder=1)
        a.text(30, z + 0.015, f"{S.NAMES[es]}, draft", color=col, ha="right", va="bottom", fontsize=S.FS_MIN)
        band(a, k, y, sd, col)
        a.plot(k, y, color=col, marker=mk, ls=ls, zorder=3, clip_on=False)
        a.text(k[-1] * 1.12, y[-1] + dy, f"{S.NAMES[es]},\nCore", color=col, ha="left", va="center", fontsize=S.FS_MIN,
               linespacing=0.95)
    symlog(a, 1, 17, [0, 1, 2, 5, 10, 17], pad=1.9)
    a.set_ylim(0, 1.08)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_ylabel("development MER")
    a.set_title("(a) no same-source training split", loc="left", pad=4)
    S.ygrid(a)

    # ---- (b) MER relative to the draft, legend above
    sets = [("lez", "Lezgi"), ("nyb", "Nyangbo"), ("ntu", "Natugu"), (japhug, "Japhug"), ("ain", "Ainu")]
    if gitksan:
        sets.append(("git", "Gitksan"))
    kmax = 0
    for (es, lab), (col, mk, ls) in zip(sets, S.LANG_CYCLE):
        k, y, sd = series(rows, es, "hybrid")
        z = draft(rows, es)
        band(b, k, y, sd, col, scale=z)
        b.plot(k, [v / z for v in y], color=col, marker=mk, ls=ls, label=lab, zorder=3,
               ms=S.MS + (1.2 if mk in "*PX" else 0))
        kmax = max(kmax, k[-1])
    b.axhline(1.0, color=S.REF, lw=S.LW_REF, ls=S.DASH, zorder=1)
    b.text(0.6, 0.975, "draft", color=S.REF, ha="left", va="top", fontsize=S.FS_MIN)
    symlog(b, 5, kmax, [0, 10, 100, 1000])
    b.set_ylim(0.5, 1.72)
    b.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
    b.set_ylabel("MER / draft MER")
    b.set_xlabel("same-source reference sentences $k$")
    S.ygrid(b)
    b.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, columnspacing=0.9, handlelength=2.3,
             borderaxespad=0.1, title="(b) same-source training split", alignment="left", title_fontsize=S.FS)
    fig.subplots_adjust(left=0.15, right=0.985, top=0.95, bottom=0.085, hspace=0.62)
    S.save(fig, "learning_curve_split_pro")


def panel_figure(plt, rows):
    panels = [("ami", "Amis ($n{=}10$)"), ("tsu", "Tsou ($n{=}18$)"),
              ("jya_unseen", "Japhug, not in GlossLM"), ("jya_seen", "Japhug, in GlossLM"),
              ("lez", "Lezgi"), ("nyb", "Nyangbo"), ("ntu", "Natugu"), ("ain", "Ainu")]
    fig, axes = plt.subplots(4, 2, figsize=(S.COL_W, 4.9))
    for ax, (es, title) in zip(axes.flat, panels):
        z = draft(rows, es)
        ax.axhline(z, color=S.DRAFT_D, lw=S.LW_REF + 0.2, ls=S.DASH, zorder=1)
        for system, col, mk, ls in (("lexonly", S.LLM, "s", (0, (4, 1.5))), ("hybrid", S.CORE, "o", "-")):
            k, y, sd = series(rows, es, system)
            band(ax, k, y, sd, col)
            ax.plot(k, y, color=col, marker=mk, ls=ls, ms=2.6, zorder=3 if system == "hybrid" else 4)
        loo = es in ("ami", "tsu")
        kmax = max(series(rows, es, "hybrid")[0])
        ticks = ([0, 1, 2, 5, 9] if es == "ami" else [0, 1, 2, 5, 17]) if loo else [0, 10, 100, 1000]
        symlog(ax, 1 if loo else 5, kmax, [t for t in ticks if t <= kmax])
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_title(title, pad=3)
        S.ygrid(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("dev. MER")
    for ax in axes[-1, :]:
        ax.set_xlabel("reference sentences $k$")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=S.CORE, marker="o", ms=2.6, label="lexicon + draft (Core)"),
         Line2D([], [], color=S.LLM, marker="s", ms=2.6, ls=(0, (4, 1.5)), label="lexicon only"),
         Line2D([], [], color=S.DRAFT_D, lw=S.LW_REF + 0.2, ls=S.DASH, label="draft, off the shelf")]
    S.legend_above(fig, h, ncol=2, handlelength=2.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.895, bottom=0.07, hspace=0.72, wspace=0.3)
    S.save(fig, "learning_curve_panels_pro")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--japhug", default="jya", choices=["jya", "jya_unseen", "jya_seen"],
                    help="Japhug evaluation subset for the body figures: all development sentences (default, the curve quoted "
                         "in the text) or only those (not) found in GlossLM")
    ap.add_argument("--no-gitksan", action="store_true")
    args = ap.parse_args()
    plt = S.setup()
    rows = load()
    single_figure(plt, rows, args.japhug, not args.no_gitksan)
    split_figure(plt, rows, args.japhug, not args.no_gitksan)
    panel_figure(plt, rows)
