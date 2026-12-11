"""fig_pitfalls: how much held-out material a participant meets in the permitted data, before and after a naive filter.

Inputs: paper/audit_extra/overlap_matrix.json (key st2027_link: ST2027 test inputs found in GlossLM rows by id prefix),
paper/analysis_extra/jya_seen_ids.json + results/data_sizes.json (Japhug dev sentences found in GlossLM).
Documented constants (no machine-readable source in results/; printed by fm27/ainu_split_check.py and quoted in
paper/audit_extra/README.md section 2): 534 of 588 ST2027 Ainu test ids are in the *train* split of the stand-alone
NINJAL release.

  python fm27/figures/fig_pitfalls.py   ->  paper/novelty_extra/fig_pitfalls.{pdf,png}
"""
import common as C

AINU_TEST_IN_NINJAL_TRAIN, AINU_TEST_N = 534, 588   # paper/audit_extra/README.md, section 2


def main():
    plt = C.setup()
    link = C.read_json(C.ROOT / "paper/audit_extra/overlap_matrix.json")["st2027_link"]
    sizes = C.read_json(C.RES / "data_sizes.json")
    jya_seen = len(C.read_json(C.AX / "jya_seen_ids.json"))
    rows = []   # (label, exposed %, residual % after the obvious filter or None, note)
    for name in ("Gitksan", "Lezgi", "Natugu", "Nyangbo"):
        t = link[f"{name}/test"]
        rows.append((f"{name} test", t["in_glosslm_any"], t["in_glosslm_st_train"], "P1"))
    rows.append(("Ainu test", 100 * AINU_TEST_IN_NINJAL_TRAIN / AINU_TEST_N, 0.0, "P2"))
    rows.append(("Japhug dev", 100 * jya_seen / sizes["jya"]["dev"], None, "P3"))
    fig, ax = plt.subplots(figsize=(3.03, 2.0))
    h = 0.34
    for i, (lab, a, b, note) in enumerate(rows):
        ax.barh(i - h / 2, a, h, color=C.C_INK, zorder=2)
        ax.text(min(a, 100) - 1.5, i - h / 2, f"{a:.0f}", ha="right", va="center_baseline", color="white", fontsize=C.FS)
        if b is not None:
            ax.barh(i + h / 2, b, h, color=C.C_LLM, hatch="////", edgecolor="white", lw=0, zorder=2)
            ax.text(b + 1.5, i + h / 2, f"{b:.1f}".rstrip("0").rstrip(".") if b else "0", ha="left", va="center",
                    color=C.C_INK, fontsize=C.FS)  # residual
        else:
            ax.text(1.5, i + h / 2, "no id marker to filter on", ha="left", va="center", color="#444444", fontsize=C.FS,
                    style="italic")
        ax.text(104, i, note, ha="left", va="center", fontsize=C.FS, color=C.C_INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("held-out inputs found with gold glosses (%)", labelpad=1.5)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", lw=0.3, color="#dddddd", zorder=0)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    hd = [Patch(fc=C.C_INK, label="in the resource as released"),
          Patch(fc=C.C_LLM, ec="white", lw=0, hatch="////", label="left after id filter")]
    fig.legend(handles=hd, loc="upper center", ncol=2, frameon=False, handlelength=1.2, handleheight=0.8,
               columnspacing=1.0, borderaxespad=0.1)
    fig.subplots_adjust(left=0.235, right=0.925, top=0.9, bottom=0.175)
    C.save(fig, "fig_pitfalls")


if __name__ == "__main__":
    main()
