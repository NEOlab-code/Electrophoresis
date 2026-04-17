from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from electrokinetics import (
    NA,
    charge_density_monovalent,
    debye_length_monovalent,
    export_curve_dataframe,
    ion_profiles_monovalent,
    planar_potential,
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

    fig = plt.figure(figsize=(11.2, 5.4))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.04, 1.0],
        height_ratios=[0.68, 0.32],
        left=0.08,
        right=0.985,
        bottom=0.14,
        top=0.90,
        wspace=0.22,
        hspace=0.12,
    )

    ax = fig.add_subplot(gs[0, 0])
    ax_rho = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[:, 1])

    # Panel A: Debye screening, split into two non-overlapping axes.
    ionic_strengths_mM = np.array([1.0, 10.0, 100.0])
    ionic_strengths_M = ionic_strengths_mM * 1e-3
    colors = [PALETTE["teal"], PALETTE["orange"], PALETTE["red"]]
    psi0 = 0.050  # 50 mV
    x_nm = np.linspace(0.0, 40.0, 1000)
    out = {"x_nm": x_nm}

    rho_store: list[tuple[np.ndarray, np.ndarray, str]] = []
    for I_mM, I_M, color in zip(ionic_strengths_mM, ionic_strengths_M, colors):
        lam = debye_length_monovalent(I_M)
        psi = planar_potential(x_nm * 1e-9, psi0_V=psi0, debye_length_m=lam)
        rho = charge_density_monovalent(
            psi,
            n0_number_density=I_M * 1000.0 * NA,
        )
        label = f"{I_mM:g} mM"
        ax.plot(x_nm, 1e3 * psi, color=color, lw=LINEWIDTH_PRIMARY, label=label)
        rho_store.append((x_nm, rho / np.min(rho), color))
        out[f"psi_mV_{int(I_mM)}mM"] = 1e3 * psi
        out[f"rho_C_per_m3_{int(I_mM)}mM"] = rho

    ax.set_xlim(0, 25)
    ax.set_ylim(0, 52)
    ax.set_ylabel(r"potential, $\psi$ (mV)")
    ax.set_title("Debye screening sharpens\nas ionic strength rises")
    ax.tick_params(labelbottom=False)
    add_legend(ax, loc="upper right")
    ax.text(
        0.97,
        0.14,
        "Debye lengths at 1, 10, 100 mM:\n9.6, 3.0, 1.0 nm",
        transform=ax.transAxes,
        fontsize=ANNOTATION_SIZE,
        ha="right",
        va="bottom",
        color=PALETTE["gray"],
        bbox=dict(facecolor="white", edgecolor="0.85", boxstyle="round,pad=0.22", alpha=0.94),
    )
    ax.spines[["top", "right"]].set_visible(False)

    for x_curve, rho_curve, color in rho_store:
        ax_rho.plot(x_curve, rho_curve, color=color, lw=LINEWIDTH_SECONDARY)
    ax_rho.set_xlim(0, 12)
    ax_rho.set_ylim(1.02, -0.02)
    ax_rho.set_xlabel(r"distance from surface, $x$ (nm)")
    ax_rho.set_ylabel(r"$\rho_e/\rho_{e,\mathrm{surf}}$")
    ax_rho.text(
        0.97,
        0.10,
        "same electrolytes: excess charge remains\nconfined closer to the interface than the\nmain potential panel visually suggests",
        transform=ax_rho.transAxes,
        fontsize=ANNOTATION_SIZE,
        ha="right",
        va="bottom",
        color=PALETTE["gray"],
    )
    ax_rho.spines[["top", "right"]].set_visible(False)

    # Panel B: shear plane and zeta potential.
    I_M = 10e-3
    lam = debye_length_monovalent(I_M)
    delta_nm = 1.0
    psi = planar_potential(x_nm * 1e-9, psi0_V=psi0, debye_length_m=lam)
    zeta = float(planar_potential(delta_nm * 1e-9, psi0_V=psi0, debye_length_m=lam))
    n_plus, n_minus = ion_profiles_monovalent(
        psi,
        n0_number_density=I_M * 1000.0 * NA,
    )

    ax2.plot(x_nm, 1e3 * psi, color=PALETTE["navy"], lw=LINEWIDTH_PRIMARY)
    ax2.axvline(delta_nm, color=PALETTE["teal"], lw=LINEWIDTH_SECONDARY, linestyle=(0, (4, 2)))
    ax2.axhline(1e3 * zeta, color=PALETTE["teal"], lw=LINEWIDTH_REFERENCE, linestyle=(0, (2, 2)))
    ax2.text(delta_nm + 0.6, 44, "shear plane", color=PALETTE["teal"], fontsize=ANNOTATION_SIZE)
    ax2.text(16.8, 36.8, fr"$\zeta = {1e3 * zeta:.1f}$ mV", color=PALETTE["teal"], ha="left", fontsize=ANNOTATION_SIZE)
    ax2.text(1.3, 48, r"$\psi_0$", color=PALETTE["navy"], fontsize=ANNOTATION_SIZE)
    ax2.set_xlabel(r"distance from surface, $x$ (nm)")
    ax2.set_ylabel(r"potential, $\psi$ (mV)")
    ax2.set_xlim(0, 25)
    ax2.set_ylim(0, 52)
    ax2.set_title("Zeta potential is defined\nat the shear plane")
    ax2.spines[["top"]].set_visible(False)

    ax2b = ax2.twinx()
    ax2b.plot(x_nm, n_plus / n_plus[-1], color=PALETTE["red"], lw=LINEWIDTH_SECONDARY, label="n+/n0")
    ax2b.plot(x_nm, n_minus / n_minus[-1], color=PALETTE["orange"], lw=LINEWIDTH_SECONDARY, label="n-/n0")
    ax2b.set_ylabel("normalized ion density")
    ax2b.set_ylim(0.0, 7.0)
    ax2b.spines[["top"]].set_visible(False)
    add_legend(ax2b, loc="upper right", bbox_to_anchor=(0.99, 0.94))
    ax2.text(
        10.8,
        14.0,
        "counterions remain enriched\ninside the interfacial zone",
        color=PALETTE["red"],
        fontsize=ANNOTATION_SIZE,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.78),
    )

    export_curve_dataframe(
        datadir / "fig02_screening_curves.csv",
        **out,
    )
    export_curve_dataframe(
        datadir / "fig02_zeta_profile.csv",
        x_nm=x_nm,
        psi_mV=1e3 * psi,
        n_plus_over_n0=n_plus / n_plus[-1],
        n_minus_over_n0=n_minus / n_minus[-1],
    )

    panel_label(ax, "A")
    panel_label(ax2, "B")

    pdf_path = figdir / "fig02_screening_and_zeta.pdf"
    png_path = pdf_path.with_suffix(".png")
    finish_figure(fig, pdf_path, png_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
