from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from electrokinetics import SphereGeometry, debye_length_monovalent, electrophoretic_mobility_sphere, export_curve_dataframe, mobility_from_obstacle_model
from style import (
    ANNOTATION_SIZE,
    LINEWIDTH_PRIMARY,
    LINEWIDTH_REFERENCE,
    MARKER_EDGE_WIDTH,
    PALETTE,
    add_legend,
    apply_style,
    finish_figure,
    panel_label,
)


def add_case_annotation(
    ax: plt.Axes,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    text: str,
    color: str,
    *,
    ha: str = "center",
    va: str = "center",
) -> None:
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords="data",
        ha=ha,
        va=va,
        fontsize=ANNOTATION_SIZE,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=color, linewidth=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="-", color=color, lw=0.9, shrinkA=2, shrinkB=2),
        zorder=6,
        annotation_clip=False,
    )


def main() -> None:
    apply_style()
    root = Path(__file__).resolve().parents[1]
    figdir = root / "figures"
    datadir = root / "data" / "generated"

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), gridspec_kw={"width_ratios": [1.0, 1.10]})
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.88, wspace=0.18)

    # Panel A: same size axis, different governing physics.
    ax = axes[0]
    size_nm = np.logspace(0, 2.7, 320)
    ionic_M = 10e-3
    lam = debye_length_monovalent(ionic_M)
    kappa_a = size_nm * 1e-9 / lam
    mu_free = np.abs(electrophoretic_mobility_sphere(zeta_V=-0.040, kappa_a=kappa_a))
    mu_free /= mu_free.max()

    mean_pore_nm = 90.0
    cv = 0.22
    rng = np.random.default_rng(999)
    mu_gel = []
    for radius in size_nm:
        geom = SphereGeometry(name="sphere", radius_nm=float(radius))
        mean_T, _ = mobility_from_obstacle_model(geom, mean_pore_nm=mean_pore_nm, cv=cv, rng=rng)
        mu_gel.append(mean_T)
    mu_gel = np.asarray(mu_gel)
    mu_gel /= mu_gel.max()

    ax.semilogx(size_nm, mu_free, color=PALETTE["teal"], lw=LINEWIDTH_PRIMARY, label="free solution (interfacial)")
    ax.semilogx(size_nm, mu_gel, color=PALETTE["red"], lw=LINEWIDTH_PRIMARY, label="gel / structured medium")
    ax.axvline(lam * 1e9, color=PALETTE["gray"], lw=LINEWIDTH_REFERENCE, linestyle=(0, (3, 2)))
    ax.text(lam * 1e9 * 1.12, 0.14, r"$a \approx \lambda_D$", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)
    ax.axvline(mean_pore_nm / 2.0, color=PALETTE["gray"], lw=LINEWIDTH_REFERENCE, linestyle=(0, (3, 2)))
    ax.text(mean_pore_nm / 2.0 * 1.04, 0.78, r"$a \approx \bar{\xi}/2$", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)
    ax.set_xlabel("characteristic size, $a$ (nm)")
    ax.set_ylabel("normalized mobility")
    ax.set_ylim(-0.02, 1.04)
    ax.set_title("Size controls different physics\nin free solution and in gels")
    add_legend(ax, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)

    # Panel B: regime map with examples.
    ax2 = axes[1]
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1e-1, 1e3)
    ax2.set_ylim(1e-3, 3)
    ax2.set_xlabel(r"thin-double-layer parameter, $\kappa a = a/\lambda_D$")
    ax2.set_ylabel(r"confinement parameter, $s/\xi$")
    ax2.set_title("A two-parameter map separates\nmetrology from separation")

    ax2.axhspan(1e-3, 0.03, color=PALETTE["teal"], alpha=0.10)
    ax2.axhspan(0.03, 0.3, color=PALETTE["orange"], alpha=0.10)
    ax2.axhspan(0.3, 3.0, color=PALETTE["red"], alpha=0.08)
    ax2.axvspan(20, 1e3, color=PALETTE["teal"], alpha=0.06)

    ax2.text(
        0.06,
        0.16,
        "unbounded electrolyte\n(zeta-diagnostic regime)",
        transform=ax2.transAxes,
        color=PALETTE["teal"],
        fontsize=ANNOTATION_SIZE,
        ha="left",
        va="center",
    )
    ax2.text(
        0.06,
        0.43,
        "weak confinement\n(crossover / soft sieving)",
        transform=ax2.transAxes,
        color=PALETTE["orange"],
        fontsize=ANNOTATION_SIZE,
        ha="left",
        va="center",
    )
    ax2.text(
        0.06,
        0.77,
        "obstacle-dominated\n(separation regime)",
        transform=ax2.transAxes,
        color=PALETTE["red"],
        fontsize=ANNOTATION_SIZE,
        ha="left",
        va="center",
    )
    ax2.text(
        0.54,
        0.96,
        r"$\kappa a \gg 1$: thin EDL",
        transform=ax2.transAxes,
        color=PALETTE["teal"],
        fontsize=ANNOTATION_SIZE,
        ha="left",
        va="top",
    )

    cases = [
        ("nanoparticle\nzeta metrology", (4.0, 0.006), (6.0, 0.010), PALETTE["navy"], "center"),
        ("electrophoretic\nink particles", (150.0, 0.004), (115.0, 0.0072), PALETTE["purple"], "center"),
        ("DNA origami in\nagarose/PAGE", (500.0, 0.55), (240.0, 0.34), PALETTE["red"], "left"),
        ("nanofilter-array\nDNA separation", (500.0, 1.2), (230.0, 1.75), PALETTE["orange"], "left"),
        ("soft / coated\nparticles", (25.0, 0.02), (17.0, 0.040), PALETTE["green"], "center"),
    ]
    for text, (x, y), xytext, color, ha in cases:
        ax2.scatter([x], [y], s=50, color=color, edgecolor="black", linewidth=MARKER_EDGE_WIDTH, zorder=5)
        add_case_annotation(ax2, (x, y), xytext, text, color, ha=ha)

    ax2.text(
        0.40,
        0.04,
        "Rate-zonal centrifugation\nis shown only as an external reference.",
        fontsize=ANNOTATION_SIZE,
        color=PALETTE["gray"],
        ha="left",
        va="bottom",
        transform=ax2.transAxes,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.18),
    )
    ax2.spines[["top", "right"]].set_visible(False)

    export_curve_dataframe(
        datadir / "fig06_same_size_different_physics.csv",
        size_nm=size_nm,
        free_solution_mobility_norm=mu_free,
        gel_mobility_norm=mu_gel,
        kappa_a=kappa_a,
    )

    for ax_, label in zip(axes, ["A", "B"]):
        panel_label(ax_, label)

    pdf_path = figdir / "fig06_regime_map_and_examples.pdf"
    png_path = pdf_path.with_suffix(".png")
    finish_figure(fig, pdf_path, png_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
