
"""Shared physical models for colloid electrophoresis figures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd

# Physical constants (SI)
EPS0 = 8.8541878128e-12  # F/m
KB = 1.380649e-23  # J/K
NA = 6.02214076e23  # 1/mol
E_CHARGE = 1.602176634e-19  # C


def ensure_dir(path: Path) -> Path:
    """Create the parent directory if it does not already exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def debye_length_monovalent(
    ionic_strength_M: np.ndarray | float,
    temperature_K: float = 298.15,
    relative_permittivity: float = 78.3,
) -> np.ndarray:
    """
    Debye length for a symmetric monovalent electrolyte.

    Parameters
    ----------
    ionic_strength_M:
        Ionic strength in mol/L.
    temperature_K:
        Absolute temperature in K.
    relative_permittivity:
        Relative permittivity of the solvent.

    Returns
    -------
    numpy.ndarray
        Debye length in meters.
    """
    I = np.asarray(ionic_strength_M, dtype=float) * 1000.0  # mol/m^3
    eps = relative_permittivity * EPS0
    lam = np.sqrt(eps * KB * temperature_K / (2.0 * NA * E_CHARGE**2 * I))
    return lam


def planar_potential(
    x_m: np.ndarray | float, psi0_V: float, debye_length_m: float
) -> np.ndarray:
    """Linearized Debye-Hückel potential near a planar interface."""
    x = np.asarray(x_m, dtype=float)
    return psi0_V * np.exp(-x / debye_length_m)


def ion_profiles_monovalent(
    psi_V: np.ndarray | float,
    n0_number_density: float,
    temperature_K: float = 298.15,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return monovalent cation/anion number densities for a given potential profile.

    Parameters
    ----------
    psi_V:
        Electrostatic potential in V.
    n0_number_density:
        Bulk number density in 1/m^3.
    temperature_K:
        Absolute temperature in K.
    """
    psi = np.asarray(psi_V, dtype=float)
    factor = E_CHARGE * psi / (KB * temperature_K)
    n_plus = n0_number_density * np.exp(-factor)
    n_minus = n0_number_density * np.exp(+factor)
    return n_plus, n_minus


def charge_density_monovalent(
    psi_V: np.ndarray | float,
    n0_number_density: float,
    temperature_K: float = 298.15,
) -> np.ndarray:
    """Return charge density rho_e for a symmetric monovalent electrolyte."""
    psi = np.asarray(psi_V, dtype=float)
    factor = E_CHARGE * psi / (KB * temperature_K)
    return -2.0 * E_CHARGE * n0_number_density * np.sinh(factor)


def henry_function_swan_furst(kappa_a: np.ndarray | float) -> np.ndarray:
    r"""
    Rational approximation for Henry's function f(κa) in the convention

        μ_e = (2 ε ζ / 3 η) f(κa)

    so that f(0)=1 (Hückel limit) and f(∞)=3/2 (Smoluchowski limit).

    The implementation uses the compact approximation commonly attributed to
    Swan and Furst (J. Colloid Interface Sci. 2012, 388, 92-94).
    """
    x = np.asarray(kappa_a, dtype=float)
    return (16.0 + 18.0 * x + 3.0 * x**2) / (16.0 + 18.0 * x + 2.0 * x**2)


def electrophoretic_mobility_sphere(
    zeta_V: float,
    kappa_a: np.ndarray | float,
    viscosity_Pa_s: float = 8.9e-4,
    relative_permittivity: float = 78.3,
) -> np.ndarray:
    r"""
    Low-potential Henry mobility of a sphere:

        μ_e = (2 ε ζ / 3 η) f(κa)
    """
    eps = relative_permittivity * EPS0
    return (2.0 * eps * zeta_V / (3.0 * viscosity_Pa_s)) * henry_function_swan_furst(
        kappa_a
    )


@dataclass(frozen=True)
class RodGeometry:
    """Minimal anisotropic object for the obstacle model."""
    name: str
    length_nm: float
    diameter_nm: float
    alignment_strength: float = 0.0  # >0 biases alignment with the field
    color: str = "#000000"
    linestyle: str = "-"

    def projected_span_nm(self, theta_rad: np.ndarray) -> np.ndarray:
        """
        Approximate projected span perpendicular to a constriction axis.

        theta = 0 means the rod is aligned with the field and presents
        its diameter; theta = pi/2 gives the full contour length.
        """
        L = self.length_nm
        d = self.diameter_nm
        return np.sqrt((d * np.cos(theta_rad)) ** 2 + (L * np.sin(theta_rad)) ** 2)


@dataclass(frozen=True)
class SphereGeometry:
    """Minimal isotropic object for the obstacle model."""
    name: str
    radius_nm: float
    color: str = "#000000"
    linestyle: str = "-"

    def projected_span_nm(self, theta_rad: np.ndarray) -> np.ndarray:
        _ = theta_rad
        return np.full_like(np.atleast_1d(theta_rad), fill_value=2.0 * self.radius_nm, dtype=float)


def orientation_weights(theta_rad: np.ndarray, alignment_strength: float) -> np.ndarray:
    """
    Distribution over orientation angle theta in [0, pi/2].

    A simple Boltzmann-like bias exp(alpha cos^2 theta) is used to mimic
    preferred alignment with the field direction without claiming a universal law.
    """
    w = np.exp(alignment_strength * np.cos(theta_rad) ** 2) * np.sin(theta_rad)
    return w / np.trapz(w, theta_rad)


def pore_distribution_lognormal(
    mean_nm: float, cv: float, n: int = 2000, rng: np.random.Generator | None = None
) -> np.ndarray:
    """
    Sample a log-normal pore-throat distribution with specified mean and coefficient of variation.
    """
    if rng is None:
        rng = np.random.default_rng(12345)
    sigma2 = np.log(1.0 + cv**2)
    sigma = np.sqrt(sigma2)
    mu = np.log(mean_nm) - 0.5 * sigma2
    return rng.lognormal(mean=mu, sigma=sigma, size=n)


def transmission_factor(pore_nm: np.ndarray, span_nm: np.ndarray) -> np.ndarray:
    r"""
    Minimal transport factor through a constriction of size ξ for an object span s.

        T(ξ,s) = Θ(ξ-s) (1 - s/ξ)^2

    The form is intentionally heuristic: it vanishes for blocked trajectories and
    penalizes near-threshold transmission. Its role is to visualize why structured
    media restore object-specific transport.
    """
    xi = np.asarray(pore_nm, dtype=float)
    s = np.asarray(span_nm, dtype=float)
    return np.where(xi > s, (1.0 - s / xi) ** 2, 0.0)


def mobility_from_obstacle_model(
    geometry: SphereGeometry | RodGeometry,
    mean_pore_nm: float,
    cv: float,
    theta_count: int = 512,
    pore_count: int = 4000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """
    Return (mean transmission, standard deviation of transmission).
    """
    if rng is None:
        rng = np.random.default_rng(12345)
    pores = pore_distribution_lognormal(mean_nm=mean_pore_nm, cv=cv, n=pore_count, rng=rng)
    theta = np.linspace(0.0, np.pi / 2.0, theta_count)
    if isinstance(geometry, RodGeometry):
        w = orientation_weights(theta, geometry.alignment_strength)
    else:
        w = np.ones_like(theta) / (theta[-1] - theta[0])
        w /= np.trapz(w, theta)
    spans = geometry.projected_span_nm(theta)
    # Matrix of T for each orientation x pore
    T = transmission_factor(pores[None, :], spans[:, None])
    # Average over orientations first, then pore statistics
    T_theta = np.trapz(T * w[:, None], theta, axis=0)
    return float(np.mean(T_theta)), float(np.std(T_theta))


def export_curve_dataframe(path: Path, **columns: Iterable[float]) -> pd.DataFrame:
    """Write a CSV file and return the DataFrame."""
    df = pd.DataFrame(columns)
    ensure_dir(path)
    df.to_csv(path, index=False)
    return df
