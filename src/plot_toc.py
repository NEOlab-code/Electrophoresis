from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from style import ANNOTATION_SIZE, LINEWIDTH_PRIMARY, LINEWIDTH_SCHEMATIC, MARKER_EDGE_WIDTH, PALETTE, apply_style, finish_figure


def main() -> None:
    apply_style()
    root = Path(__file__).resolve().parents[1]
    figdir = root / "figures"

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.0), constrained_layout=True)

    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.annotate("", xy=(0.92, 0.90), xytext=(0.10, 0.90), arrowprops=dict(arrowstyle="->", lw=LINEWIDTH_SCHEMATIC, color=PALETTE["gray"]))
    ax.text(0.51, 0.94, "field", ha="center", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)
    ax.add_patch(Circle((0.34, 0.52), 0.12, facecolor=PALETTE["navy"], edgecolor="black", lw=MARKER_EDGE_WIDTH))
    ax.add_patch(Circle((0.34, 0.52), 0.20, facecolor="none", edgecolor=PALETTE["teal"], lw=1.2, linestyle=(0, (3, 2))))
    for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        ax.text(0.34 + 0.17 * np.cos(ang), 0.52 + 0.17 * np.sin(ang), "+", color=PALETTE["red"], ha="center", va="center", fontsize=8.8)
    ax.annotate("", xy=(0.74, 0.52), xytext=(0.52, 0.52), arrowprops=dict(arrowstyle="->", lw=LINEWIDTH_PRIMARY, color=PALETTE["teal"]))
    ax.text(0.52, 0.16, "free solution\ninterfacial slip", ha="center", va="center", fontsize=9.6)

    ax2 = axes[1]
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.annotate("", xy=(0.92, 0.90), xytext=(0.10, 0.90), arrowprops=dict(arrowstyle="->", lw=LINEWIDTH_SCHEMATIC, color=PALETTE["gray"]))
    ax2.text(0.51, 0.94, "field", ha="center", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)
    rng = np.random.default_rng(3)
    for _ in range(18):
        x, y = rng.uniform(0.08, 0.92), rng.uniform(0.16, 0.78)
        r = rng.uniform(0.03, 0.055)
        ax2.add_patch(Circle((x, y), r, facecolor=PALETTE["lightgray"], edgecolor="white", lw=0.5))
    ax2.add_patch(Rectangle((0.15, 0.47), 0.18, 0.05, angle=24, facecolor=PALETTE["orange"], edgecolor="black", lw=MARKER_EDGE_WIDTH))
    pts = np.array([[0.14, 0.50], [0.28, 0.58], [0.36, 0.47], [0.50, 0.56], [0.63, 0.45], [0.77, 0.53]])
    ax2.plot(pts[:, 0], pts[:, 1], color=PALETTE["red"], lw=LINEWIDTH_PRIMARY)
    ax2.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=LINEWIDTH_PRIMARY))
    ax2.text(0.53, 0.16, "gel\nobstacle transport", ha="center", va="center", fontsize=9.6)

    pdf_path = figdir / "toc_graphic_upgraded.pdf"
    png_path = figdir / "toc_graphic_upgraded.png"
    finish_figure(fig, pdf_path, png_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
