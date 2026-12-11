"""fig_error_decomposition_pro (unified style, acl_style.py; data source identical to fig_error_decomposition.py): what the off-the-shelf draft gets wrong, per language (stacked shares of missed gold morphemes).

Input: paper/analysis_extra/error_decomposition.csv (written by fm27/analysis/error_decomposition.py); nothing typed in.
  python fm27/figures/fig_error_decomposition_pro.py   ->  paper/figures_pro/fig_error_decomposition_pro.{pdf,png}
"""
import acl_style as S
import common as C

ROWS = [("ami", "Amis"), ("tsu", "Tsou"), ("eve", "Even"), ("ckb", "Mukri K."), ("jya_unseen", "Japhug, other"),
        ("jya_seen", "Japhug, in GlossLM")]
# (csv column, legend label, colour, hatch) -- hue = error family (blue: tags, orange: stems, hatched grey: structure), lightness = sub-type;
# here hue does not encode the system component
CATS = [("share_err_a_tag_rename", "tag: consistent rename", S.CORE_L, None),
        ("share_err_b_tag_wrong", "tag: other", S.CORE, None),
        ("share_err_c_stem_near", "stem: near miss", S.LLM_L, None),
        ("share_err_c_stem_other", "stem: other", S.LLM, None),
        ("share_err_d_segmentation", "segmentation", S.GREY_L, S.HATCH),
        ("share_err_e_word_misalign", "word alignment", S.GREY_D, S.HATCH)]


def main():
    plt = S.setup()
    data = {r["set"]: r for r in C.read_csv(C.AX / "error_decomposition.csv")}
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.35))
    for i, (key, name) in enumerate(ROWS):
        r, left = data[key], 0.0
        tot = sum(float(r[c]) for c, *_ in CATS)
        assert abs(tot - 100) < 0.5, (key, tot)
        for col, _lab, colour, hatch in CATS:
            v = float(r[col])
            ax.barh(i, v, 0.7, left=left, color=colour, edgecolor="white", lw=0.5, hatch=hatch, zorder=2)
            if v >= 9:
                dark = colour in (S.CORE, S.GREY_D, S.LLM)
                t = ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center_baseline", fontsize=S.FS_MIN,
                            color="white" if dark else S.INK, zorder=4)
                if hatch:
                    t.set_bbox(dict(fc=colour, ec="none", pad=0.6))
            left += v
        ax.text(101.5, i, f'{int(r["n_errors"]):,}', ha="left", va="center_baseline", fontsize=S.FS_MIN)
    ax.text(101.5, -0.75, "errors", ha="left", va="center_baseline", fontsize=S.FS_MIN)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([f'{n}\n($n{{=}}{int(data[k]["n_sent"])}$)' for k, n in ROWS], linespacing=1.0)
    ax.invert_yaxis()
    ax.set_ylim(len(ROWS) - 0.5, -1.0)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("share of the draft's morpheme errors (%)")
    ax.tick_params(axis="y", length=0, pad=3)
    pass  # boxed style: keep all spines  (was: ax.spines["left"].set_visible(False))
    from matplotlib.patches import Patch
    h = [Patch(fc=c, ec="white", lw=0.3, hatch=ht, label=lab) for _col, lab, c, ht in CATS]
    S.legend_above(fig, h, ncol=2, columnspacing=1.2, handlelength=1.3)
    fig.subplots_adjust(left=0.315, right=0.885, top=0.78, bottom=0.15)
    S.save(fig, "fig_error_decomposition_pro")


if __name__ == "__main__":
    main()
