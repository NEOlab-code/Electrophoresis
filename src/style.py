"""Shared plotting style for the figure package."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager


PALETTE = {
    "navy": "#1f3b73",
    "teal": "#2a9d8f",
    "orange": "#e07a1f",
    "red": "#c9485b",
    "gray": "#6c757d",
    "lightgray": "#d9d9d9",
    "gold": "#c9a227",
    "green": "#5c946e",
    "purple": "#7b6ba8",
}

PREFERRED_SANS = ["Arial", "Arimo", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]
_AVAILABLE_FONTS = {f.name for f in fontManager.ttflist}
if "Arial" in _AVAILABLE_FONTS:
    SANS_STACK = PREFERRED_SANS
else:
    SANS_STACK = [f for f in PREFERRED_SANS if f != "Arial"]

# Journal-style typography system
BASE_FONT_SIZE = 8.8
AXIS_LABEL_SIZE = 10.0
TICK_LABEL_SIZE = 8.5
PANEL_TITLE_SIZE = 10.8
PANEL_LABEL_SIZE = 12.5
ANNOTATION_SIZE = 8.2
LEGEND_FONT_SIZE = 10.0

# Line-width system
LINEWIDTH_PRIMARY = 2.35
LINEWIDTH_SECONDARY = 1.75
LINEWIDTH_REFERENCE = 1.05
LINEWIDTH_SCHEMATIC = 1.35
LINEWIDTH_BOUNDARY = 0.90
MARKER_EDGE_WIDTH = 0.70

LEGEND_FONT = FontProperties(family=SANS_STACK, size=LEGEND_FONT_SIZE)


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": SANS_STACK,
            "font.size": BASE_FONT_SIZE,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "axes.titlesize": PANEL_TITLE_SIZE,
            "axes.titlepad": 5.5,
            "axes.linewidth": LINEWIDTH_BOUNDARY,
            "axes.labelpad": 4.0,
            "xtick.labelsize": TICK_LABEL_SIZE,
            "ytick.labelsize": TICK_LABEL_SIZE,
            "xtick.major.width": LINEWIDTH_BOUNDARY,
            "ytick.major.width": LINEWIDTH_BOUNDARY,
            "xtick.minor.width": LINEWIDTH_BOUNDARY * 0.85,
            "ytick.minor.width": LINEWIDTH_BOUNDARY * 0.85,
            "xtick.major.size": 4.5,
            "ytick.major.size": 4.5,
            "xtick.minor.size": 2.6,
            "ytick.minor.size": 2.6,
            "lines.linewidth": LINEWIDTH_PRIMARY,
            "legend.fontsize": LEGEND_FONT_SIZE,
            "legend.title_fontsize": LEGEND_FONT_SIZE,
            "legend.handlelength": 2.2,
            "legend.labelspacing": 0.42,
            "legend.columnspacing": 1.00,
            "legend.borderaxespad": 0.50,
            "figure.dpi": 200,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.default": "regular",
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
        }
    )


def add_legend(ax: plt.Axes, *args, **kwargs):
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("prop", LEGEND_FONT)
    legend = ax.legend(*args, **kwargs)
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontproperties(LEGEND_FONT)
    return legend


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.08,
        1.03,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.15, alpha=0.92),
        zorder=30,
    )


def finish_figure(fig: plt.Figure, pdf_path: Path, png_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight")

    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm is not None:
        stem = png_path.with_suffix("")
        subprocess.run(
            [pdftoppm, "-png", "-singlefile", "-r", "250", str(pdf_path), str(stem)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        fig.savefig(png_path, bbox_inches="tight", dpi=400)
