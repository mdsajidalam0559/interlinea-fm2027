"""fig_pitfalls_pro (unified style, acl_style.py; data sources identical to fig_pitfalls.py): how much held-out material a participant meets in the permitted data, before and after a naive filter.

Inputs: paper/audit_extra/overlap_matrix.json (key st2027_link: ST2027 test inputs found in GlossLM rows by id prefix),
paper/analysis_extra/jya_seen_ids.json + results/data_sizes.json (Japhug dev sentences found in GlossLM).
Documented constants (no machine-readable source in results/; printed by fm27/ainu_split_check.py and quoted in
paper/audit_extra/README.md section 2): 534 of 588 ST2027 Ainu test ids are in the *train* split of the stand-alone
NINJAL release.

  python fm27/figures/fig_pitfalls_pro.py   ->  paper/figures_pro/fig_pitfalls_pro.{pdf,png}
"""
import acl_style as S
import common as C

AINU_TEST_IN_NINJAL_TRAIN, AINU_TEST_N = 534, 588   # paper/audit_extra/README.md, section 2


def main():
    plt = S.setup()
    link = C.read_json(C.ROOT / "paper/audit_extra/overlap_matrix.json")["st2027_link"]
    sizes = C.read_json(C.RES / "data_sizes.json")
    jya_seen = len(C.read_json(C.AX / "jya_seen_ids.json"))
    rows = []   # (label, exposed %, residual % after the obvious filter or None, note)
    for name in ("Gitksan", "Lezgi", "Natugu", "Nyangbo"):
        t = link[f"{name}/test"]
        rows.append((f"{name} test", t["in_glosslm_any"], t["in_glosslm_st_train"], "P1"))
    rows.append(("Ainu test", 100 * AINU_TEST_IN_NINJAL_TRAIN / AINU_TEST_N, 0.0, "P2"))
    rows.append(("Japhug dev.", 100 * jya_seen / sizes["jya"]["dev"], None, "P3"))
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.3))
    h = 0.36
    for i, (lab, a, b, note) in enumerate(rows):
        ax.barh(i - h / 2, a, h, color=S.GREY_D, edgecolor=S.INK, lw=0.4, zorder=2)
        ax.text(min(a, 100) - 1.5, i - h / 2, f"{a:.0f}", ha="right", va="center_baseline", color="white",
                fontsize=S.FS_MIN)
        if b is not None:
            if b:
                S.bar(ax, i + h / 2, b, h, S.LLM, S.HATCH, horizontal=True)
            ax.text(b + 1.5, i + h / 2, f"{b:.1f}".rstrip("0").rstrip(".") if b else "0", ha="left",
                    va="center_baseline", fontsize=S.FS_MIN)  # residual
        else:
            ax.text(1.5, i + h / 2, "no id marker to filter on", ha="left", va="center_baseline", color=S.GREY_D,
                    fontsize=S.FS_MIN, style="italic")
        ax.text(104, i, note, ha="left", va="center_baseline", fontsize=S.FS_TICK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("held-out inputs found with gold glosses (%)")
    ax.tick_params(axis="y", length=0, pad=3)
    pass  # boxed style: keep all spines  (was: ax.spines["left"].set_visible(False))
    S.xgrid(ax)
    hd = [S.patch(S.GREY_D, "in the resource as released"), S.patch(S.LLM, "left after id filter", S.HATCH)]
    S.legend_above(fig, hd, ncol=2, columnspacing=1.0, handlelength=1.3)
    fig.subplots_adjust(left=0.25, right=0.92, top=0.895, bottom=0.16)
    S.save(fig, "fig_pitfalls_pro")


if __name__ == "__main__":
    main()
