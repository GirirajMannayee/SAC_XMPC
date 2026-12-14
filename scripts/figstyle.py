"""Minimal plotting style used by the figure scripts (plain matplotlib).

The published figures in figures/ were drawn with an equivalent house style; this module
reproduces its settings closely enough for the scripts to regenerate every panel.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SIZES = (9, 8, 7)
_FRAME = "open"


def apply_figure_style(frame="open", font=None, sizes=(9, 8, 7), grid=False):
    """Set fonts, three-step size ladder, ticks, legends and saving defaults."""
    global _SIZES, _FRAME
    _SIZES, _FRAME = tuple(sizes), frame
    base, mid, small = _SIZES
    rc = {
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.titleweight": "regular", "axes.titlelocation": "left",
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.grid": grid,
        "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": frame == "boxed", "axes.spines.right": frame == "boxed",
        "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
    }
    if font:
        rc["font.family"] = "sans-serif"
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    plt.rcParams.update(rc)


def set_frame(ax, style="open"):
    vis = {"open": (True, True, False, False), "boxed": (True, True, True, True),
           "none": (False, False, False, False)}[style]
    for side, v in zip(("left", "bottom", "top", "right"), vis):
        ax.spines[side].set_visible(v)


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    letter = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=fontsize or _SIZES[0] + 1, va="bottom", ha="left")


def goodness_arrow(ax, text="higher = better", loc="upper left", axis="y", fontsize=None, arrow=None):
    if arrow is None:
        low = text.lower().startswith("lower")
        arrow = ("↓" if low else "↑") if axis == "y" else ("←" if low else "→")
    pos = {"upper left": (0.02, 0.98, "left", "top"), "upper right": (0.98, 0.98, "right", "top"),
           "lower left": (0.02, 0.02, "left", "bottom"), "lower right": (0.98, 0.02, "right", "bottom")}[loc]
    ax.text(pos[0], pos[1], f"{arrow} {text}", transform=ax.transAxes, ha=pos[2], va=pos[3],
            fontsize=fontsize or _SIZES[1], color="#6B6B6B")


def render_check(*a, **k):
    """Layout check placeholder (the original used a bounding-box checker); returns no findings."""
    return dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())


def panel_crops(*a, **k):
    return {}
