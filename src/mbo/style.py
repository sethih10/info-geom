"""One colour, one meaning, in every figure of the project."""
import matplotlib as mpl

PAIR = "#257de0"      # blue   : two-body (pairwise) order
HIGHER = "#f47230"    # orange : beyond pairwise (three-body and above)
DATA = "#00b894"      # aqua   : observed data / counts of entries
NEUTRAL = "#9c9c9c"   # grey   : excluded, baseline or reference
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def use():
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    })
SEQ = "#6a4ce2"       # violet : one-site-after-another (autoregressive) models
LATENT = "#a3195b"    # crimson: models on learned latent bits (route B of T1)
