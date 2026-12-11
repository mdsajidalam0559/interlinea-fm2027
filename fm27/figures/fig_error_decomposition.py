"""fig_error_decomposition: what the off-the-shelf draft gets wrong, per language (stacked shares of missed gold morphemes).

Input: paper/analysis_extra/error_decomposition.csv (written by fm27/analysis/error_decomposition.py); nothing typed in.
  python fm27/figures/fig_error_decomposition.py   ->  paper/novelty_extra/fig_error_decomposition.{pdf,png}
"""
import common as C

ROWS = [("ami", "Amis"), ("tsu", "Tsou"), ("eve", "Even"), ("ckb", "Mukri K."), ("jya_unseen", "Japhug, unseen"),
        ("jya_seen", "Japhug, seen")]
# (csv column, legend label, colour, hatch) -- hue = family (tags / stems / structure), lightness = sub-type
CATS = [("share_err_a_tag_rename", "tag: consistent rename", "#9cc3ee", None),
        ("share_err_b_tag_wrong", "tag: other", "#1f5fa8", None),
        ("share_err_c_stem_near", "stem: near miss", "#f9cdb3", None),
        ("share_err_c_stem_other", "stem: other", "#eb6834", None),
        ("share_err_d_segmentation", "segmentation", "#d9d9d9", "////"),
        ("share_err_e_word_misalign", "word alignment", "#6b6b6b", "////")]


def main():
    plt = C.setup()
    data = {r["set"]: r for r in C.read_csv(C.AX / "error_decomposition.csv")}
    fig, ax = plt.subplots(figsize=(3.03, 2.1))
    for i, (key, name) in enumerate(ROWS):
        r, left = data[key], 0.0
        tot = sum(float(r[c]) for c, *_ in CATS)
        assert abs(tot - 100) < 0.5, (key, tot)
        for col, _lab, colour, hatch in CATS:
            v = float(r[col])
            ax.barh(i, v, 0.68, left=left, color=colour, edgecolor="white", lw=0.4, hatch=hatch, zorder=2)
            if v >= 9:
                dark = colour in ("#1f5fa8", "#6b6b6b", "#eb6834")
                t = ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=C.FS,
                            color="white" if dark else C.C_INK, zorder=4)
                if hatch:
                    t.set_bbox(dict(fc=colour, ec="none", pad=0.6))
            left += v
        ax.text(101.5, i, f'{int(r["n_errors"])}', ha="left", va="center", fontsize=C.FS, color=C.C_INK)
    ax.text(101.5, -0.72, "errors", ha="left", va="center", fontsize=C.FS, color=C.C_INK)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([f'{n} ($n{{=}}{int(data[k]["n_sent"])}$)' for k, n in ROWS])
    ax.invert_yaxis()
    ax.set_ylim(len(ROWS) - 0.5, -0.95)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("share of the draft's morpheme errors (%)", labelpad=1.5)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    from matplotlib.patches import Patch
    h = [Patch(fc=c, ec="white", lw=0.3, hatch=ht, label=lab) for _col, lab, c, ht in CATS]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, handlelength=1.2, handleheight=0.8,
               columnspacing=0.9, labelspacing=0.25, borderaxespad=0.1, handletextpad=0.4)
    fig.subplots_adjust(left=0.335, right=0.905, top=0.85, bottom=0.15)
    C.save(fig, "fig_error_decomposition")


if __name__ == "__main__":
    main()
