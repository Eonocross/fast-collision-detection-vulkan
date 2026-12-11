"""Shared matplotlib style for the paper's data plots (paper/figures/src/plot_*.py).

ACM requires embedded TrueType/Type 1 fonts, so pdf.fonttype = 42 (no Type 3).
Sizes are set for the printed width: acmtog \\columnwidth = 241 pt (3.33 in), \\textwidth = 506 pt (7.0 in).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLUMN_IN = 241.0 / 72.27
TEXT_IN = 506.0 / 72.27

# Categorical slots 1-3 (validated all-pairs for colour-vision deficiency; the two lighter slots are
# below 3:1 contrast on white, so every series also has its own marker/line style and a label).
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
GRAY = "#8c8c8c"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"


def apply():
    serif = ["Linux Libertine O", "Libertinus Serif", "STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"]
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": serif,
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "ytick.minor.size": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.5,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })
