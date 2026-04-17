from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Polygon
import numpy as np

from style import (
    ANNOTATION_SIZE,
    LINEWIDTH_PRIMARY,
    LINEWIDTH_SCHEMATIC,
    MARKER_EDGE_WIDTH,
    PALETTE,
    PANEL_TITLE_SIZE,
    apply_style,
    finish_figure,
    panel_label,
)


def draw_free_solution(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.annotate(
        "",
        xy=(0.92, 0.9),
        xytext=(0.08, 0.9),
        arrowprops=dict(arrowstyle="->", lw=LINEWIDTH_SCHEMATIC, color=PALETTE["gray"]),
    )
    ax.text(0.50, 0.93, "applied field $E$", ha="center", va="bottom", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)

    particle = Circle((0.35, 0.52), 0.10, facecolor=PALETTE["navy"], edgecolor="black", lw=MARKER_EDGE_WIDTH)
    edl = Circle((0.35, 0.52), 0.17, facecolor="none", edgecolor=PALETTE["teal"], lw=1.2, linestyle=(0, (3, 2)))
    ax.add_patch(edl)
    ax.add_patch(particle)

    angles = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    for ang in angles:
        r = 0.145 + 0.015 * np.sin(3 * ang)
        x = 0.35 + r * np.cos(ang)
        y = 0.52 + r * np.sin(ang)
        ax.text(x, y, "+", color=PALETTE["red"], ha="center", va="center", fontsize=8.2, fontweight="bold")

    ax.add_patch(FancyArrowPatch((0.45, 0.52), (0.77, 0.52), arrowstyle="->", mutation_scale=12, lw=LINEWIDTH_PRIMARY, color=PALETTE["teal"]))
    ax.text(0.61, 0.56, "electro-osmotic slip", color=PALETTE["teal"], ha="center", fontsize=ANNOTATION_SIZE)
    ax.add_patch(FancyArrowPatch((0.20, 0.30), (0.48, 0.30), arrowstyle="->", mutation_scale=12, lw=LINEWIDTH_PRIMARY, color=PALETTE["navy"]))
    ax.text(0.34, 0.25, "particle drift", color=PALETTE["navy"], ha="center", fontsize=ANNOTATION_SIZE)

    ax.text(0.35, 0.52, "colloid", color="white", ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax.text(0.35, 0.72, "EDL", color=PALETTE["teal"], ha="center", fontsize=ANNOTATION_SIZE)
    ax.text(0.03, 0.07, "free solution:\ninterfacial electrohydrodynamics", ha="left", va="bottom", fontsize=PANEL_TITLE_SIZE - 0.4, fontweight="bold")
    ax.text(0.03, 0.00, r"mobility mainly reports on $\zeta$ when $\kappa a \gg 1$", ha="left", va="bottom", fontsize=ANNOTATION_SIZE)


def draw_gel(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.annotate(
        "",
        xy=(0.92, 0.9),
        xytext=(0.08, 0.9),
        arrowprops=dict(arrowstyle="->", lw=LINEWIDTH_SCHEMATIC, color=PALETTE["gray"]),
    )
    ax.text(0.50, 0.93, "same applied field $E$", ha="center", va="bottom", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)

    rng = np.random.default_rng(4)
    for _ in range(23):
        x, y = rng.uniform(0.12, 0.88), rng.uniform(0.14, 0.82)
        r = rng.uniform(0.035, 0.060)
        ax.add_patch(Circle((x, y), r, facecolor=PALETTE["lightgray"], edgecolor="0.45", lw=0.5))

    rod = Polygon(
        [[0.18, 0.46], [0.34, 0.52], [0.36, 0.47], [0.20, 0.41]],
        closed=True,
        facecolor=PALETTE["orange"],
        edgecolor="black",
        lw=MARKER_EDGE_WIDTH,
    )
    ax.add_patch(rod)
    ax.text(0.27, 0.58, "origami / anisotropic object", color=PALETTE["orange"], ha="center", fontsize=ANNOTATION_SIZE)

    path = np.array([[0.12, 0.46], [0.23, 0.46], [0.28, 0.60], [0.44, 0.56], [0.54, 0.43], [0.72, 0.48]])
    ax.plot(path[:, 0], path[:, 1], color=PALETTE["red"], lw=LINEWIDTH_PRIMARY, linestyle=(0, (4, 2)))
    ax.annotate("", xy=path[-1], xytext=path[-2], arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=LINEWIDTH_PRIMARY))
    ax.text(0.57, 0.64, "collisions,\nreorientation,\ntrapping", color=PALETTE["red"], ha="left", va="center", fontsize=ANNOTATION_SIZE)

    ax.text(0.03, 0.07, "gel:\nstructured-medium transport", ha="left", va="bottom", fontsize=PANEL_TITLE_SIZE - 0.4, fontweight="bold")
    ax.text(0.03, 0.00, "band position depends on pore statistics, shape, defects", ha="left", va="bottom", fontsize=ANNOTATION_SIZE)


def draw_centrifugation(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(Rectangle((0.38, 0.12), 0.24, 0.70, facecolor="#f7f7f7", edgecolor="black", lw=0.8))
    for i, c in enumerate(np.linspace(0.92, 0.60, 70)):
        ax.add_patch(Rectangle((0.38, 0.12 + i * 0.01), 0.24, 0.01, facecolor=(0.75, 0.84, 0.96, 1 - 0.01 * i), edgecolor="none"))

    for y, col, txt in [(0.62, PALETTE["navy"], "compact"), (0.49, PALETTE["orange"], "target"), (0.34, PALETTE["red"], "aggregates")]:
        ax.add_patch(Rectangle((0.40, y), 0.20, 0.035, facecolor=col, edgecolor="none", alpha=0.85))
        ax.text(0.65, y + 0.018, txt, va="center", color=col, fontsize=ANNOTATION_SIZE)

    ax.annotate("", xy=(0.18, 0.75), xytext=(0.18, 0.28), arrowprops=dict(arrowstyle="->", lw=LINEWIDTH_PRIMARY, color=PALETTE["gray"]))
    ax.text(0.18, 0.79, "centrifugal\nfield", ha="center", va="bottom", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)

    ax.text(0.03, 0.07, "Rate-zonal centrifugation", ha="left", va="bottom", fontsize=PANEL_TITLE_SIZE - 0.4, fontweight="bold")
    ax.text(0.03, 0.00, "mass/compactness/hydrodynamic size\ninstead of interfacial electrokinetics", ha="left", va="bottom", fontsize=ANNOTATION_SIZE)


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), constrained_layout=True)

    draw_free_solution(axes[0])
    draw_gel(axes[1])
    draw_centrifugation(axes[2])

    for ax, lab in zip(axes, ["A", "B", "C"]):
        panel_label(ax, lab)

    pdf_path = Path(__file__).resolve().parents[1] / "figures" / "fig01_overview_free_vs_gel.pdf"
    png_path = pdf_path.with_suffix(".png")
    finish_figure(fig, pdf_path, png_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
