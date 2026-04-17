from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from electrokinetics import (
    RodGeometry,
    SphereGeometry,
    export_curve_dataframe,
    mobility_from_obstacle_model,
)
from style import (
    ANNOTATION_SIZE,
    LINEWIDTH_PRIMARY,
    LINEWIDTH_SCHEMATIC,
    MARKER_EDGE_WIDTH,
    PALETTE,
    add_legend,
    apply_style,
    finish_figure,
    panel_label,
)


def draw_network_schematic(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rng = np.random.default_rng(2)
    centers = rng.uniform(0.08, 0.92, size=(23, 2))
    radii = rng.uniform(0.028, 0.055, size=23)
    for (cx, cy), r in zip(centers, radii):
        ax.add_patch(Circle((cx, cy), r, facecolor=PALETTE["lightgray"], edgecolor="white", lw=0.6))

    path = np.array([
        [0.08, 0.53], [0.20, 0.56], [0.29, 0.49], [0.41, 0.51], [0.53, 0.45], [0.66, 0.48], [0.80, 0.43], [0.92, 0.47]
    ])
    ax.plot(path[:, 0], path[:, 1], color=PALETTE["teal"], lw=LINEWIDTH_PRIMARY)
    ax.annotate("", xy=path[-1], xytext=path[-2], arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=LINEWIDTH_PRIMARY))
    ax.text(0.02, 0.90, "structured medium", fontsize=9.4, fontweight="bold")
    ax.text(0.02, 0.82, "pore throats + orientation + collisions", fontsize=ANNOTATION_SIZE)

    ax.add_patch(Circle((0.20, 0.17), 0.045, facecolor=PALETTE["navy"], edgecolor="black", lw=MARKER_EDGE_WIDTH))
    ax.text(0.29, 0.165, "sphere", va="center")
    rod = Rectangle((0.47, 0.13), 0.16, 0.04, angle=14, facecolor=PALETTE["orange"], edgecolor="black", lw=MARKER_EDGE_WIDTH)
    ax.add_patch(rod)
    ax.text(0.67, 0.165, "compact rod", va="center")
    rod2 = Rectangle((0.43, 0.04), 0.28, 0.035, angle=32, facecolor=PALETTE["red"], edgecolor="black", lw=MARKER_EDGE_WIDTH)
    ax.add_patch(rod2)
    ax.text(0.75, 0.06, "elongated rod", va="center")

    ax.annotate("field", xy=(0.90, 0.95), xytext=(0.74, 0.95), arrowprops=dict(arrowstyle="->", lw=LINEWIDTH_SCHEMATIC, color=PALETTE["gray"]))


def main() -> None:
    apply_style()
    root = Path(__file__).resolve().parents[1]
    figdir = root / "figures"
    datadir = root / "data" / "generated"

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [1.0, 1.18, 1.08]})
    fig.subplots_adjust(left=0.05, right=0.985, bottom=0.16, top=0.88, wspace=0.30)

    draw_network_schematic(axes[0])

    rng = np.random.default_rng(123)
    geometries = [
        SphereGeometry(name="sphere (30 nm)", radius_nm=15.0, color=PALETTE["navy"], linestyle="-"),
        RodGeometry(name="rod 40x6 nm", length_nm=40.0, diameter_nm=6.0, alignment_strength=0.6, color=PALETTE["orange"], linestyle="-"),
        RodGeometry(name="rod 100x6 nm", length_nm=100.0, diameter_nm=6.0, alignment_strength=0.6, color=PALETTE["red"], linestyle="-"),
        RodGeometry(name="rod 100x6 nm, aligned", length_nm=100.0, diameter_nm=6.0, alignment_strength=3.5, color=PALETTE["teal"], linestyle=(0, (3, 2))),
    ]

    mean_pores = np.linspace(18.0, 180.0, 38)
    cv_fixed = 0.25
    ax = axes[1]
    curve_store: dict[str, np.ndarray] = {"mean_pore_nm": mean_pores}
    for geom in geometries:
        means = []
        stds = []
        for xi in mean_pores:
            m, s = mobility_from_obstacle_model(geom, mean_pore_nm=xi, cv=cv_fixed, rng=rng)
            means.append(m)
            stds.append(s)
        means_arr = np.asarray(means)
        ax.plot(mean_pores, means_arr, color=geom.color, lw=LINEWIDTH_PRIMARY, linestyle=geom.linestyle, label=geom.name)
        key = geom.name.replace(" ", "_").replace("x", "x").replace(",", "")
        curve_store[f"mu_norm_{key}"] = means_arr
        curve_store[f"sigma_{key}"] = np.asarray(stds)

    ax.set_xlabel(r"mean pore-throat size, $\bar{\xi}$ (nm)")
    ax.set_ylabel(r"normalized mobility, $\mu_{gel}/\mu_0$ (proxy)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Pore entry immediately restores\ngeometry sensitivity")
    add_legend(
        ax,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.95,
    )
    ax.spines[["top", "right"]].set_visible(False)

    ax2 = axes[2]
    cvs = np.linspace(0.05, 0.55, 26)
    mean_pore_fixed = 75.0
    disp_store: dict[str, np.ndarray] = {"pore_cv": cvs}
    for geom in geometries:
        dispersions = []
        for cv in cvs:
            mean_T, std_T = mobility_from_obstacle_model(geom, mean_pore_nm=mean_pore_fixed, cv=cv, rng=rng)
            dispersions.append(std_T / max(mean_T, 1e-8))
        disp_arr = np.asarray(dispersions)
        ax2.plot(cvs, disp_arr, color=geom.color, lw=LINEWIDTH_PRIMARY, linestyle=geom.linestyle, label=geom.name)
        key = geom.name.replace(" ", "_").replace("x", "x").replace(",", "")
        disp_store[f"dispersion_{key}"] = disp_arr

    ax2.set_xlabel("pore-size coefficient of variation")
    ax2.set_ylabel(r"band-broadening proxy, $\sigma_T/\langle T\rangle$")
    ax2.set_ylim(0, 2.2)
    ax2.set_title("Disorder broadens bands\nand amplifies object sensitivity")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.text(0.07, 1.95, r"$\bar{\xi}=75$ nm", fontsize=ANNOTATION_SIZE, color=PALETTE["gray"])

    export_curve_dataframe(datadir / "fig05_obstacle_mobility_curves.csv", **curve_store)
    export_curve_dataframe(datadir / "fig05_obstacle_dispersion_curves.csv", **disp_store)

    for ax_, label in zip(axes, ["A", "B", "C"]):
        panel_label(ax_, label)

    pdf_path = figdir / "fig05_obstacle_dominated_transport.pdf"
    png_path = pdf_path.with_suffix(".png")
    finish_figure(fig, pdf_path, png_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
