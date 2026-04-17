from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from electrokinetics import (
    debye_length_monovalent,
    electrophoretic_mobility_sphere,
    export_curve_dataframe,
    henry_function_swan_furst,
)
from style import (
    ANNOTATION_SIZE,
    LINEWIDTH_PRIMARY,
    LINEWIDTH_REFERENCE,
    LINEWIDTH_SECONDARY,
    PALETTE,
    add_legend,
    apply_style,
    finish_figure,
    panel_label,
)


def main() -> None:
    apply_style()
    root = Path(__file__).resolve().parents[1]
    figdir = root / "figures"
    datadir = root / "data" / "generated"

    fig = plt.figure(figsize=(11.0, 4.9))
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.0, 1.07],
        left=0.08,
        right=0.98,
        bottom=0.13,
        top=0.90,
        wspace=0.18,
    )

    # Panel A: Henry crossover.
    ax = fig.add_subplot(outer[0, 0])
    kappa_a = np.logspace(-2, 3, 800)
    f = henry_function_swan_furst(kappa_a)
    ax.semilogx(kappa_a, f, color=PALETTE["navy"], lw=LINEWIDTH_PRIMARY, label="Henry function")
    ax.axhline(1.0, color=PALETTE["gray"], lw=LINEWIDTH_REFERENCE, linestyle=(0, (3, 2)))
    ax.axhline(1.5, color=PALETTE["gray"], lw=LINEWIDTH_REFERENCE, linestyle=(0, (3, 2)))
    ax.text(0.013, 1.03, "Huckel limit", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)
    ax.text(38, 1.525, "Smoluchowski limit", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)
    ax.axvspan(0.01, 0.2, color=PALETTE["lightgray"], alpha=0.25)
    ax.axvspan(0.2, 20, color=PALETTE["orange"], alpha=0.08)
    ax.axvspan(20, 1e3, color=PALETTE["teal"], alpha=0.08)
    ax.text(0.04, 1.44, "thick EDL", ha="center", fontsize=ANNOTATION_SIZE)
    ax.text(2.0, 1.44, "crossover", ha="center", fontsize=ANNOTATION_SIZE, color=PALETTE["orange"])
    ax.text(200, 1.44, "thin EDL", ha="center", fontsize=ANNOTATION_SIZE, color=PALETTE["teal"])
    ax.set_xlabel(r"$\kappa a = a/\lambda_D$")
    ax.set_ylabel(r"Henry function, $f(\kappa a)$")
    ax.set_ylim(0.95, 1.56)
    ax.set_title("Henry crossover reveals the route\nto the Smoluchowski limit")
    ax.spines[["top", "right"]].set_visible(False)
    add_legend(ax, loc="lower right")

    # Panel B: ionic-strength dependence split into two stacked axes.
    right = outer[0, 1].subgridspec(2, 1, height_ratios=[2.2, 1.3], hspace=0.08)
    ax2 = fig.add_subplot(right[0, 0])
    ax2_kappa = fig.add_subplot(right[1, 0], sharex=ax2)

    ionic_mM = np.logspace(-2, 2, 400)
    ionic_M = ionic_mM * 1e-3
    zeta = -0.040
    radii_nm = [5.0, 25.0, 100.0, 500.0]
    colors = [PALETTE["red"], PALETTE["orange"], PALETTE["teal"], PALETTE["navy"]]
    curve_data = {"ionic_strength_mM": ionic_mM}

    lam = debye_length_monovalent(ionic_M)
    for a_nm, color in zip(radii_nm, colors):
        kappa_a_curve = a_nm * 1e-9 / lam
        mu = electrophoretic_mobility_sphere(zeta_V=zeta, kappa_a=kappa_a_curve)
        mu_scaled = np.abs(mu) / np.max(np.abs(mu))
        ax2.semilogx(ionic_mM, mu_scaled, color=color, lw=LINEWIDTH_PRIMARY, label=f"a = {a_nm:g} nm")
        ax2_kappa.semilogx(ionic_mM, kappa_a_curve, color=color, lw=LINEWIDTH_SECONDARY)
        curve_data[f"mu_norm_radius_{int(a_nm)}nm"] = mu_scaled
        curve_data[f"kappa_a_radius_{int(a_nm)}nm"] = kappa_a_curve

    ax2.set_ylabel(r"$|\mu_e|/|\mu_e|_{max}$")
    ax2.set_ylim(0.62, 1.03)
    ax2.set_title("Larger particles reach the thin-EDL regime\nat lower ionic strength")
    ax2.tick_params(labelbottom=False)
    ax2.spines[["top", "right"]].set_visible(False)
    add_legend(ax2, loc="lower right", bbox_to_anchor=(0.98, 0.03))

    ax2_kappa.axhline(20, color=PALETTE["gray"], lw=LINEWIDTH_REFERENCE, linestyle=(0, (2, 2)))
    ax2_kappa.set_yscale("log")
    ax2_kappa.set_ylim(1e-1, 1e3)
    ax2_kappa.set_xlabel("ionic strength (mM, monovalent)")
    ax2_kappa.set_ylabel(r"$\kappa a$")
    ax2_kappa.spines[["top", "right"]].set_visible(False)
    ax2_kappa.text(
        0.02,
        0.82,
        "corresponding κa trajectories",
        fontsize=ANNOTATION_SIZE,
        color=PALETTE["gray"],
        transform=ax2_kappa.transAxes,
        ha="left",
        va="center",
    )
    ax2_kappa.text(
        0.02,
        0.62,
        r"$\kappa a \approx 20$",
        fontsize=ANNOTATION_SIZE,
        color=PALETTE["gray"],
        transform=ax2_kappa.transAxes,
        ha="left",
        va="center",
    )

    export_curve_dataframe(
        datadir / "fig03_henry_crossover.csv",
        kappa_a=kappa_a,
        henry_function=f,
    )
    export_curve_dataframe(
        datadir / "fig03_ionic_strength_dependence.csv",
        **curve_data,
    )

    panel_label(ax, "A")
    panel_label(ax2, "B")

    pdf_path = figdir / "fig03_henry_crossover_and_ionic_strength.pdf"
    png_path = pdf_path.with_suffix(".png")
    finish_figure(fig, pdf_path, png_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
