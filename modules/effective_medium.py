"""
effective_medium.py — Effective Medium Theory for Composite Permittivity

--- PHYSICS BACKGROUND ---

A nanocomposite is a *mixture* of (at least) two materials: the polymer matrix
and the conductive/magnetic filler. Effective Medium Theory (EMT) predicts the
bulk electromagnetic properties of the mixture from the properties of its
components and their volume fractions.

Two classical models are implemented:

  1. MAXWELL-GARNETT (MG): Works best for low-to-moderate filler loadings
     where the filler particles are isolated inside the matrix (dilute limit).
     Assumes ellipsoidal inclusions parameterised by a depolarization factor L.

  2. BRUGGEMAN SELF-CONSISTENT (BG): Better for higher volume fractions where
     filler particles touch each other. Treats matrix and filler symmetrically
     (self-consistent). Predicts a percolation transition.

Filler shape controls the depolarization factor L:
    Sphere  → L = 1/3
    Disk    → L ≈ 0   (flat platelet, e.g. graphene)
    Needle  → L ≈ 1   (elongated rod, e.g. CNT along field direction)

References:
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    [6] Wiley Polymer Composites (2025) — Structural design, 3D gradient shielding
"""

import numpy as np
from config import EPS_0


# ---------------------------------------------------------------------------
# Shape factor presets
# ---------------------------------------------------------------------------
SHAPE_FACTORS = {
    "sphere": 1.0 / 3.0,   # isotropic — no preferred axis
    "disk":   0.01,         # very flat — like graphene platelets
    "needle": 0.95,         # very elongated — like CNT aligned with field
}


def wt_to_vol_fraction(wt_fraction, rho_filler, rho_matrix=1200.0):
    """
    Convert weight fraction to volume fraction.

    Because different fillers have very different densities (graphene ~2200 kg/m³,
    Fe3O4 ~5200 kg/m³), the same weight fraction corresponds to very different
    volume fractions.

    Parameters
    ----------
    wt_fraction : float
        Filler weight fraction (0–1). Example: 0.05 = 5 wt%.
    rho_filler : float
        Filler material density [kg/m³].
    rho_matrix : float
        Polymer matrix density [kg/m³]. Default: 1200 (epoxy).

    Returns
    -------
    float
        Volume fraction (0–1).
    """
    # Derived from:  phi = (w/rho_f) / (w/rho_f + (1-w)/rho_m)
    w = np.clip(wt_fraction, 0.0, 0.999)
    return (w / rho_filler) / (w / rho_filler + (1.0 - w) / rho_matrix)


def _complex_eps(eps_r, sigma, freq):
    """
    Build complex permittivity from real permittivity and conductivity.

    The imaginary part comes from the conductivity loss:
        ε_complex = ε₀ · (ε_r  −  j · σ / (ω·ε₀))

    Parameters
    ----------
    eps_r : float
        Real relative permittivity.
    sigma : float
        Conductivity [S/m].
    freq : float
        Frequency [Hz].

    Returns
    -------
    complex
        Complex permittivity [F/m].
    """
    omega = 2.0 * np.pi * freq
    return EPS_0 * (eps_r - 1j * sigma / (omega * EPS_0))


def maxwell_garnett(eps_matrix, eps_filler, volume_fraction, L=1.0 / 3.0):
    """
    Maxwell-Garnett effective medium theory for ellipsoidal inclusions.

    Suitable for: dilute suspensions (volume fraction < ~20%), well-dispersed
    filler particles that do not form a percolating network.

    The generalised MG formula for a single depolarization factor L:

        A = phi · (ε_f − ε_m) / (L·(ε_f − ε_m) + ε_m)
        ε_eff = ε_m · (1 + A·(1−L)) / (1 − A·L)

    For spheres (L = 1/3) this reduces to the classical Clausius-Mossotti relation.

    Parameters
    ----------
    eps_matrix : complex
        Permittivity of the polymer matrix [F/m].
    eps_filler : complex
        Permittivity of the filler material [F/m].
    volume_fraction : float
        Filler volume fraction (0–1).
    L : float
        Depolarization factor: 1/3 = sphere, ~0 = disk, ~1 = needle.

    Returns
    -------
    complex
        Effective permittivity ε_eff [F/m].

    References
    ----------
    [6] Wiley Polymer Composites (2025) — Structural design, 3D gradient shielding
    """
    phi = volume_fraction
    em  = eps_matrix
    ef  = eps_filler

    # Clausius-Mossotti-type polarisability factor
    A = phi * (ef - em) / (L * (ef - em) + em)

    eps_eff = em * (1.0 + A * (1.0 - L)) / (1.0 - A * L)
    return eps_eff


def bruggeman(eps_matrix, eps_filler, volume_fraction):
    """
    Bruggeman self-consistent effective medium theory (spherical inclusions).

    Suitable for: higher volume fractions and near the percolation threshold
    where filler particles form a connected network. Treats both phases on
    equal footing (unlike MG which privileges the matrix).

    The Bruggeman equation (for spheres, L = 1/3):
        phi · (ε_f − ε_eff) / (ε_f + 2·ε_eff)
      + (1−phi) · (ε_m − ε_eff) / (ε_m + 2·ε_eff)  =  0

    This is a quadratic in ε_eff, solved analytically:
        2·ε_eff² − ε_eff·[3φ(ε_f−ε_m) − (ε_f−2ε_m)] − ε_f·ε_m = 0

    Parameters
    ----------
    eps_matrix : complex
        Permittivity of the polymer matrix [F/m].
    eps_filler : complex
        Permittivity of the filler material [F/m].
    volume_fraction : float
        Filler volume fraction (0–1).

    Returns
    -------
    complex
        Effective permittivity ε_eff [F/m].

    References
    ----------
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    """
    phi = volume_fraction
    em  = eps_matrix
    ef  = eps_filler

    # Quadratic coefficients: a·x² + b·x + c = 0
    a = 2.0
    b = -(3.0 * phi * (ef - em) - (ef - 2.0 * em))
    c = -ef * em

    discriminant = b ** 2 - 4.0 * a * c

    # numpy's sqrt handles complex discriminants correctly
    sqrt_disc = np.sqrt(discriminant + 0j)
    x1 = (-b + sqrt_disc) / (2.0 * a)
    x2 = (-b - sqrt_disc) / (2.0 * a)

    # The physical root has a non-negative imaginary part (passive, lossy medium)
    # and positive real part. For phi → 0, ε_eff → ε_m; choose accordingly.
    if np.abs(x1 - em) < np.abs(x2 - em):
        return x1
    return x2


def effective_conductivity(sigma_matrix, sigma_filler, volume_fraction,
                           L=1.0 / 3.0, model="maxwell_garnett"):
    """
    Predict the effective DC conductivity of a composite using EMT.

    Conductivity enters through the imaginary part of the complex permittivity.
    We compute ε_eff at a representative frequency (1 GHz) and extract σ_eff.

    Parameters
    ----------
    sigma_matrix : float
        Matrix conductivity [S/m]. For insulating polymer, use a small value ~1e-12.
    sigma_filler : float
        Filler conductivity [S/m].
    volume_fraction : float
        Filler volume fraction (0–1).
    L : float
        Depolarization factor (for Maxwell-Garnett only).
    model : str
        'maxwell_garnett' or 'bruggeman'.

    Returns
    -------
    float
        Effective conductivity σ_eff [S/m].

    References
    ----------
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    """
    freq = 1.0e9  # 1 GHz — representative frequency for DC-like conductivity
    omega = 2.0 * np.pi * freq

    # Build complex permittivities from real eps_r=1 (purely conductive assumption)
    em = _complex_eps(1.0, sigma_matrix, freq)
    ef = _complex_eps(1.0, sigma_filler,  freq)

    if model == "bruggeman":
        eps_eff = bruggeman(em, ef, volume_fraction)
    else:
        eps_eff = maxwell_garnett(em, ef, volume_fraction, L=L)

    # Extract effective conductivity from imaginary part:  σ = −Im(ε_eff) · ω
    sigma_eff = float(-np.imag(eps_eff) * omega)
    return max(sigma_eff, 0.0)


def emt_vs_loading(sigma_matrix, sigma_filler, rho_filler,
                   wt_pct_array, L=1.0 / 3.0, rho_matrix=1200.0):
    """
    Compute effective conductivity vs. filler loading (wt%) for both MG and BG.

    Convenience function used by the visualizer.

    Parameters
    ----------
    sigma_matrix : float
        Matrix conductivity [S/m].
    sigma_filler : float
        Filler conductivity [S/m].
    rho_filler : float
        Filler density [kg/m³].
    wt_pct_array : ndarray
        Array of weight-percentage loading values (0–100).
    L : float
        Depolarization factor for Maxwell-Garnett.
    rho_matrix : float
        Matrix density [kg/m³].

    Returns
    -------
    tuple
        (mg_sigma, bg_sigma) — two ndarrays of effective conductivity [S/m].
    """
    mg_sigma = np.zeros(len(wt_pct_array))
    bg_sigma = np.zeros(len(wt_pct_array))

    for i, wt in enumerate(wt_pct_array):
        phi = wt_to_vol_fraction(wt / 100.0, rho_filler, rho_matrix)
        mg_sigma[i] = effective_conductivity(
            sigma_matrix, sigma_filler, phi, L=L, model="maxwell_garnett")
        bg_sigma[i] = effective_conductivity(
            sigma_matrix, sigma_filler, phi, L=L, model="bruggeman")

    return mg_sigma, bg_sigma
