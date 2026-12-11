"""Unified figure style for the paper (ACL two-column format, Times body font).

Every *_pro.py script in this directory uses this module, and paper/figures_pro/pipeline*.tex uses the same hex
codes, so that charts, the pipeline diagram and tables read as one system.

    import acl_style as S
    plt = S.setup()
    fig, ax = plt.subplots(figsize=(S.COL_W, 2.2))
    ...
    S.save(fig, "my_figure")          # -> paper/figures_pro/my_figure.{pdf,png}

Design rules
  * Figures are drawn at their print size (COL_W = 3.03 in = one ACL column, TEXT_W = 6.30 in = full width) and are
    included at natural size (\\includegraphics without scaling, or width=\\columnwidth / \\textwidth, which is the same).
    Then the font sizes below are the printed sizes: 8 pt labels, 7.5 pt ticks, never below 7 pt.
  * Colour encodes the system component and nothing else:
        DRAFT (teal)  = off-the-shelf PolyGloss draft        CORE (blue) = training-free correction layer
        LLM (orange)  = LLM branch                           GREY        = data stores, structure, reference lines
    The three hues stay apart under protan/deutan/tritan simulation and have different lightness
    (L* about 74 / 35 / 57), so they also separate in greyscale.  Anything that must survive a greyscale print
    additionally gets a hatch (bars) or its own marker + line style (curves).
  * When colour has to encode languages instead (learning curve), use LANG_CYCLE: at most four hues, each line with a
    unique marker and line style.
  * Vector PDF with embedded TrueType (fonttype 42); PNG preview at 200 dpi.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "paper/figures_pro"

# ---------------------------------------------------------------- sizes (inches / points)
COL_W = 3.03      # ACL column width, 7.7 cm
TEXT_W = 6.30     # ACL text width, 16 cm
FS = 8            # axis labels, legend, panel titles
FS_TICK = 7.5     # tick labels
FS_MIN = 7        # smallest text allowed (value labels, notes)
LW = 1.1          # data lines
LW_REF = 0.8      # reference lines
MS = 3.2          # marker size

# ---------------------------------------------------------------- palette
INK = "#222222"        # text, axes, outlines
DRAFT = "#74C6B4"      # teal, fills                (draft: PolyGloss off the shelf)
DRAFT_D = "#1E8573"    # teal, lines and outlines
DRAFT_T = "#DDF1EC"    # teal tint, box fill
CORE = "#1B4F8F"       # blue                       (Core: training-free correction layer)
CORE_L = "#9DBFE6"     # light blue, second shade
CORE_T = "#DCE8F6"     # blue tint, box fill
LLM = "#D9622B"        # orange                     (LLM branch)
LLM_L = "#F3B796"      # light orange, second shade
LLM_T = "#FBE6DA"      # orange tint, box fill
GREY_D = "#6B6B6B"     # dark grey (structure, secondary text)
GREY = "#B5B5B5"       # mid grey
GREY_L = "#D9D9D9"     # light grey (hatched fills)
GREY_T = "#EFEFEF"     # grey tint (data stores)
GRID = "#DDDDDD"
REF = "#555555"        # reference lines

HATCH = "////"         # "optimistic" / secondary condition
HATCH_ALT = "...."

# categorical cycle for curves: (colour, marker, line style); <= 4 hues, every line unique in marker AND dash
LANG_CYCLE = [
    (CORE, "o", "-"),
    (LLM, "s", "-"),
    (DRAFT_D, "^", "-"),
    (INK, "D", "-"),
    (CORE, "v", (0, (4, 1.5))),
    (LLM, "P", (0, (4, 1.5))),
    (DRAFT_D, "X", (0, (4, 1.5))),
    (INK, "*", (0, (4, 1.5))),
]
DASH = (0, (3.5, 2))   # reference lines

NAMES = {"git": "Gitksan", "ain": "Ainu", "lez": "Lezgi", "ntu": "Natugu", "nyb": "Nyangbo",
         "ami": "Amis", "eve": "Even", "jya": "Japhug", "ckb": "Mukri K.", "tsu": "Tsou"}


def setup():
    """Apply the rcParams and return pyplot."""
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "legend.fontsize": FS,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.6, "axes.spines.top": True, "axes.spines.right": True,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5,
        "lines.linewidth": LW, "lines.markersize": MS, "lines.markeredgewidth": 0,
        "hatch.linewidth": 0.6, "patch.linewidth": 0.4,
        "grid.color": GRID, "grid.linewidth": 0.4, "axes.axisbelow": True,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.1, "legend.labelspacing": 0.3, "legend.borderaxespad": 0.2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200, "figure.dpi": 200,
    })
    return plt


def save(fig, name, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    print("wrote", out / f"{name}.pdf", "and .png")


def ygrid(ax):
    ax.grid(axis="y", zorder=0)


def xgrid(ax):
    ax.grid(axis="x", zorder=0)


def fmt(v, nd=2):
    """Value label without the leading zero (.36), as in the paper's tables."""
    s = f"{v:.{nd}f}"
    return s[1:] if s.startswith("0.") else s


def bar(ax, x, y, w, colour, hatch=None, horizontal=False, left=0.0, edge=INK, **kw):
    """Bar with a thin ink outline; hatched bars get white hatch lines on the fill and the outline on top."""
    f = ax.barh if horizontal else ax.bar
    pos = dict(left=left) if horizontal else dict(bottom=left)
    if hatch is None:
        return f(x, y, w, color=colour, edgecolor=edge, lw=0.4, zorder=2, **pos, **kw)
    f(x, y, w, color=colour, edgecolor="white", lw=0, hatch=hatch, zorder=2, **pos, **kw)
    return f(x, y, w, color="none", edgecolor=edge, lw=0.4, zorder=3, **pos)


def patch(colour, label, hatch=None, edge=INK):
    from matplotlib.patches import Patch
    if hatch is None:
        return Patch(fc=colour, ec=edge, lw=0.4, label=label)
    return Patch(fc=colour, ec="white", lw=0, hatch=hatch, label=label)


def legend_above(fig, handles, ncol, y=1.0, **kw):
    """Figure-level legend above the axes: never on the data."""
    opts = dict(loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y), handleheight=0.85)
    opts.update(kw)
    return fig.legend(handles=handles, **opts)


def lightness(hex_colour):
    """CIE L* of a colour: use it to check that a new palette entry separates in greyscale."""
    r, g, b = (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return 116 * y ** (1 / 3) - 16 if y > 0.008856 else 903.3 * y


if __name__ == "__main__":
    for n in ("DRAFT", "DRAFT_D", "DRAFT_T", "CORE", "CORE_L", "CORE_T", "LLM", "LLM_L", "LLM_T", "GREY_D", "GREY",
              "GREY_L", "GREY_T", "INK"):
        print(f"{n:8s} {globals()[n]}  L* = {lightness(globals()[n]):.0f}")
