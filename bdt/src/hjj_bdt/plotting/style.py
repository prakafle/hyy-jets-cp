"""One plotting style for every figure. Colours follow the entity (process, CP
point, strategy), never its rank. The first three slots of the validated
categorical palette are used, which are CVD-safe for all pairs."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a"]  # blue, orange, aqua
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

PROCESS_COLORS = {"aajj": SLOTS[0], "vbf": SLOTS[1], "ggh": SLOTS[2]}
PROCESS_LABELS = {"aajj": r"$\gamma\gamma jj$", "vbf": "VBF + VH", "ggh": "ggH + 2j"}
STRATEGY_COLORS = [SLOTS[0], SLOTS[1], SLOTS[2]]
CP_POINTS = [((1, 0), r"$a_t=1, b_t=0$"), ((1, 1), r"$a_t=1, b_t=1$"), ((0, 1), r"$a_t=0, b_t=1$")]
CP_COLORS = {cp: SLOTS[i] for i, (cp, _) in enumerate(CP_POINTS)}

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

LINEWIDTH = 2.0


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": LINEWIDTH, "font.size": 11, "legend.frameon": False,
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def process_color(p: str) -> str:
    return PROCESS_COLORS.get(p, INK_2)


def process_label(p: str) -> str:
    return PROCESS_LABELS.get(p, p)


def save(fig, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


apply_style()
