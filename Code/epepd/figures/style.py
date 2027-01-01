"""Shared figure style: typography, colors and the visual grammar of the evidence types.

The typography and categorical colors follow the authors' previous figure set (Times New Roman
text, STIX mathematics, TrueType font embedding, 8.5-pt base size, the same eight-color
categorical palette and ink tones). The visual grammar used in every figure:

    measurement             markers (filled), thin connecting line where a sequence is shown
    model prediction        solid line, no markers
    uncertainty             shaded band (prediction or confidence interval) in the series color
    counterfactual          dashed line in the series color (model-based, not observed)
    tolerance / threshold   thin dash-dotted line in LIMIT_RED

Color assignments are validated with :mod:`epepd.figures.palette` (tests/test_figures.py):
the eight categorical colors pass the adjacent-pair checks used for line and bar charts; the
six protocol-family colors used in scatter plots pass the normal-vision check for all pairs and
reach the color-vision-deficiency floor band, so each family additionally has its own marker.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

COL_WIDTH_IN, PAGE_WIDTH_IN = 3.45, 7.16          # single- and double-column widths (inches)
PNG_DPI = 600

CAT = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
       "magenta": "#e87ba4", "green": "#008300", "violet": "#4a3aa7", "red": "#e34948"}
INK_PRIMARY, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
LIMIT_RED = "#d03b3b"
GRID_GREY = "#b7b6ae"

# Oxford protocol families (color) and cycling period (marker): the 10 groups are a 6 x 2 design
FAMILY = {1: "C/2 CC + rest", 3: "C/2 CC + rest", 2: "C/4 CC + rest", 4: "C/4 CC + rest",
          5: "C/2 continuous", 6: "Calendar 90 % SoC", 7: "C/2 CC-CV + rest", 8: "C/2 CC-CV + rest",
          9: "C/2 CC-CV + float", 10: "C/2 CC-CV + float"}
FAMILY_COLORS = {"C/2 CC + rest": CAT["blue"], "C/4 CC + rest": CAT["aqua"], "C/2 continuous": CAT["yellow"],
                 "Calendar 90 % SoC": CAT["green"], "C/2 CC-CV + rest": CAT["violet"],
                 "C/2 CC-CV + float": CAT["red"]}
GROUP_MARKER = {1: "o", 2: "o", 7: "o", 9: "o", 3: "s", 4: "s", 8: "s", 10: "s", 5: "^", 6: "D"}
GROUP_LABEL = {1: "G1 (1 d / 5 d)", 2: "G2 (1 d / 5 d)", 3: "G3 (2 d / 10 d)", 4: "G4 (2 d / 10 d)",
               5: "G5 (continuous)", 6: "G6 (calendar)", 7: "G7 (1 d / 5 d)", 8: "G8 (2 d / 10 d)",
               9: "G9 (1 d / 5 d)", 10: "G10 (2 d / 10 d)"}

# Evidence types (experimental, experimentally derived, model-based) and their colors in summary graphics
EVIDENCE_COLORS = {"experimental": INK_PRIMARY, "experimentally derived": CAT["blue"],
                   "model-based, validated": CAT["aqua"], "model-based, counterfactual": CAT["orange"]}

STYLE = dict(
    measured=dict(marker="o", ms=3.2, lw=0.8, mew=0.0),
    model=dict(lw=1.3, ls="-"),
    counterfactual=dict(lw=1.2, ls=(0, (4.0, 2.0))),
    tolerance=dict(lw=0.9, ls=(0, (5.0, 1.5, 1.0, 1.5)), color=LIMIT_RED),
    band_alpha=0.20,
)


def apply_style() -> None:
    """Matplotlib settings shared by all figures."""
    plt.rcdefaults()
    plt.rcParams.update({
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "lines.linewidth": 1.3, "axes.grid": True, "grid.linewidth": 0.6, "grid.alpha": 0.7,
        "grid.color": GRID_GREY, "axes.edgecolor": "#c3c2b7", "figure.dpi": 150, "savefig.dpi": PNG_DPI,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "axes.axisbelow": True, "legend.frameon": False,
        "axes.titleweight": "normal", "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
        "axes.labelcolor": INK_PRIMARY, "text.color": INK_PRIMARY,
    })


def panel_label(ax, label: str, xy=(-0.16, 1.04), fontsize: float = 10.0, **kw) -> None:
    """Panel label "(a)" in axes coordinates, top-left of the panel."""
    ax.text(*xy, f"({label})", transform=ax.transAxes, fontsize=fontsize, va="bottom", ha="left",
            fontweight="bold", **kw)


def tint(color, alpha: float):
    """Opaque tint of a color over white (keeps the grid behind filled areas)."""
    return tuple(alpha * c + (1 - alpha) for c in to_rgb(color))


def diverging_temperature_cmap():
    """Cold-reference-warm map for aging temperature (blue - gray at 25 degC - red)."""
    return LinearSegmentedColormap.from_list("temp_div", [CAT["blue"], "#c9c8c1", CAT["red"]])


def sequential_cmap(color=CAT["blue"]):
    return LinearSegmentedColormap.from_list("seq", ["#f4f4f1", color])


def save_figure(fig, name: str, out_dir, formats=("pdf", "png")) -> list[Path]:
    """Write a figure as vector PDF and 600-dpi PNG; returns the written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        fig.savefig(p, format=fmt, dpi=PNG_DPI if fmt == "png" else None, bbox_inches="tight", pad_inches=0.02,
                    metadata={"Creator": None, "Producer": None} if fmt == "pdf" else None)
        paths.append(p)
    return paths
