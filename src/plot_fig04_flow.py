from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from electrokinetics import export_curve_dataframe
from style import (
    ANNOTATION_SIZE,
    LINEWIDTH_BOUNDARY,
    LINEWIDTH_PRIMARY,
    LINEWIDTH_REFERENCE,
    LINEWIDTH_SCHEMATIC,
    MARKER_EDGE_WIDTH,
    PALETTE,
    add_legend,
    apply_style,
    finish_figure,
    panel_label,
)


def stokeslet_slice(x: np.ndarray, y: np.ndarray, epsilon: float = 0.14) -> tuple[np.ndarray, np.ndarray]:
    """Regularized 3D Stokeslet sliced in the x-y plane for a force along +x."""
    r2 = x**2 + y**2 + epsilon**2
    r = np.sqrt(r2)
    ux = 1.0 / r + x**2 / r**3
    uy = x * y / r**3
    return ux, uy


def source_dipole_slice(x: np.ndarray, y: np.ndarray, epsilon: float = 0.14) -> tuple[np.ndarray, np.ndarray]:
    """Regularized force-free dipolar flow decaying as r^-3 for a dipole along +x."""
    r2 = x**2 + y**2 + epsilon**2
    r = np.sqrt(r2)
    ux = (3.0 * x**2 / r2 - 1.0) / r**3
    uy = (3.0 * x * y / r2) / r**3
    return ux, uy


def normalized_magnitude(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    mag = np.sqrt(ux**2 + uy**2)
    return mag / np.nanmax(mag)


def electroosmotic_profile(y_over_h: np.ndarray, kappa_h: float = 18.0) -> np.ndarray:
    y = np.asarray(y_over_h, dtype=float)
    profile = 1.0 - np.cosh(kappa_h * y) / np.cosh(kappa_h)
    return profile / np.max(profile)


def poiseuille_profile(y_over_h: np.ndarray) -> np.ndarray:
    y = np.asarray(y_over_h, dtype=float)
    return 1.0 - y**2


def main() -> None:
    apply_style()
    root = Path(__file__).resolve().parents[1]
    figdir = root / "figures"
    datadir = root / "data" / "generated"

    fig = plt.figure(figsize=(11.4, 7.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95])
    fig.subplots_adjust(left=0.07, right=0.94, bottom=0.09, top=0.92, wspace=0.15, hspace=0.18)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    grid = np.linspace(-2.7, 2.7, 160)
    X, Y = np.meshgrid(grid, grid)
    R = np.sqrt(X**2 + Y**2)
    mask = R < 0.5

    for ax, field_fn, title, cmap_color in [
        (ax1, stokeslet_slice, "Forced particle:\nStokeslet-like outer flow", PALETTE["orange"]),
        (ax2, source_dipole_slice, "Electrophoresis:\nforce-free dipolar outer flow", PALETTE["teal"]),
    ]:
        Ux, Uy = field_fn(X, Y)
        Ux = np.where(mask, np.nan, Ux)
        Uy = np.where(mask, np.nan, Uy)
        speed = normalized_magnitude(Ux, Uy)
        ax.streamplot(
            grid,
            grid,
            Ux,
            Uy,
            color=speed,
            density=1.15,
            linewidth=0.95,
            cmap="viridis",
            arrowsize=0.8,
        )
        circle = Circle((0.0, 0.0), 0.5, facecolor=cmap_color, edgecolor="black", lw=MARKER_EDGE_WIDTH, zorder=10)
        ax.add_patch(circle)
        ax.annotate(
            "",
            xy=(2.35, 2.35),
            xytext=(1.25, 2.35),
            arrowprops=dict(arrowstyle="->", lw=LINEWIDTH_SCHEMATIC, color=PALETTE["gray"]),
        )
        ax.text(1.75, 2.48, "applied field", ha="center", color=PALETTE["gray"], fontsize=ANNOTATION_SIZE)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(-2.7, 2.7)
        ax.set_ylim(-2.7, 2.7)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    rr = np.logspace(0, 2.0, 600)
    u_forced = 1.0 / rr
    u_free = 1.0 / rr**3
    ax3.loglog(rr, u_forced / u_forced[0], color=PALETTE["orange"], lw=LINEWIDTH_PRIMARY, label="forced outer flow (r^-1)")
    ax3.loglog(rr, u_free / u_free[0], color=PALETTE["teal"], lw=LINEWIDTH_PRIMARY, label="electrophoretic outer flow (r^-3)")
    ax3.set_xlabel(r"distance from center, $r/a$")
    ax3.set_ylabel("normalized outer velocity")
    ax3.set_title("Force-free electrophoresis leaves\na short-ranged far field")
    add_legend(ax3, loc="lower left")
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.text(
        0.58,
        0.78,
        "force-free motion leaves\nno Stokeslet",
        color=PALETTE["teal"],
        fontsize=ANNOTATION_SIZE,
        transform=ax3.transAxes,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.2),
    )

    y = np.linspace(-1.0, 1.0, 600)
    u_poiseuille = poiseuille_profile(y)
    u_eo = electroosmotic_profile(y, kappa_h=18.0)
    ax4.plot(u_poiseuille, y, color=PALETTE["orange"], lw=LINEWIDTH_PRIMARY, label="pressure-driven")
    ax4.plot(u_eo, y, color=PALETTE["teal"], lw=LINEWIDTH_PRIMARY, label="electro-osmotic")
    ax4.fill_betweenx(y, 0, u_eo, where=np.abs(y) > 0.82, color=PALETTE["teal"], alpha=0.10)
    ax4.axhline(-1.0, color="black", lw=LINEWIDTH_BOUNDARY)
    ax4.axhline(1.0, color="black", lw=LINEWIDTH_BOUNDARY)
    ax4.text(1.01, 1.04, "wall", fontsize=ANNOTATION_SIZE, ha="right")
    ax4.text(1.01, -1.12, "wall", fontsize=ANNOTATION_SIZE, ha="right")
    ax4.set_xlabel(r"velocity / $u_{max}$")
    ax4.set_ylabel(r"channel coordinate, $y/H$")
    ax4.set_xlim(0, 1.05)
    ax4.set_ylim(-1.15, 1.15)
    ax4.set_title("Thin-layer slip produces\nplug-like electro-osmotic flow")
    add_legend(
        ax4,
        loc="center left",
        bbox_to_anchor=(0.04, 0.72),
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        framealpha=0.95,
    )
    ax4.spines[["top", "right"]].set_visible(False)

    export_curve_dataframe(
        datadir / "fig04_flow_signatures.csv",
        r_over_a=rr,
        forced_velocity_norm=u_forced / u_forced[0],
        electrophoretic_velocity_norm=u_free / u_free[0],
    )
    export_curve_dataframe(
        datadir / "fig04_channel_profiles.csv",
        y_over_h=y,
        poiseuille=u_poiseuille,
        electroosmotic=u_eo,
    )

    for ax, label in zip([ax1, ax2, ax3, ax4], ["A", "B", "C", "D"]):
        panel_label(ax, label)

    pdf_path = figdir / "fig04_flow_signatures.pdf"
    png_path = pdf_path.with_suffix(".png")
    finish_figure(fig, pdf_path, png_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
