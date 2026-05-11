"""
percolation.py — Percolation Network Model for Electrical Conductivity

--- PHYSICS BACKGROUND ---

Below a critical filler loading (the *percolation threshold* φ_c), the filler
particles are too sparse to form a continuous conductive network — the composite
behaves as an insulator.

Above φ_c, particles start to touch, forming a percolating (spanning) cluster.
The composite suddenly becomes conductive. This insulator-to-conductor transition
is described by the power-law (critical-exponent) model:

    σ_eff = σ₀ · (φ − φ_c) ^ t    for  φ > φ_c
    σ_eff ≈ 0                       for  φ ≤ φ_c

where:
    φ   : filler volume fraction
    φ_c : percolation threshold (unique to each filler geometry)
    t   : critical exponent (~2 in 3-D, lower for 2-D fillers like graphene)
    σ₀  : intrinsic conductivity of the filler

WHY does φ_c differ between fillers?
    • CNT / Graphene: very high aspect ratio → form networks at very low loading.
    • Carbon Black: compact spheres → need much more to form a network.
    • Fe3O4: heavy magnetic particles → highest threshold, lowest conductivity.

References:
    [3] Springer Nature J. Mater. Sci. (2025) — RGO/MWCNT foams, percolation at 3 wt%
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
"""

import numpy as np
from config import PERCOLATION_PARAMS, RHO_MATRIX


# ---------------------------------------------------------------------------
# Weight % → Volume Fraction Conversion
# ---------------------------------------------------------------------------

def wt_to_vol_fraction(wt_pct, rho_filler, rho_matrix=RHO_MATRIX):
    """
    Convert filler loading in weight-percent to volume fraction.

    This conversion is necessary because the percolation model uses volume
    fraction (φ), while experimental data is usually reported in weight
    percent (wt%).

    Parameters
    ----------
    wt_pct : float or ndarray
        Filler loading [wt%], e.g. 5 means 5 grams filler per 100 g composite.
    rho_filler : float
        Filler density [kg/m³].
    rho_matrix : float
        Matrix (polymer) density [kg/m³]. Default: 1200 (epoxy).

    Returns
    -------
    float or ndarray
        Volume fraction φ (dimensionless, 0–1).
    """
    w = np.clip(wt_pct / 100.0, 0.0, 0.999)
    return (w / rho_filler) / (w / rho_filler + (1.0 - w) / rho_matrix)


# ---------------------------------------------------------------------------
# Percolation Model
# ---------------------------------------------------------------------------

def conductivity_percolation(phi, filler_type):
    """
    Compute effective composite conductivity using the percolation power law.

    Below the threshold, the conductivity is set to a very small but non-zero
    value (1e-12 S/m) to avoid log(0) issues in plotting.

    Parameters
    ----------
    phi : float or ndarray
        Filler volume fraction (0–1).
    filler_type : str
        One of the keys in PERCOLATION_PARAMS (e.g. 'CNT', 'Graphene').

    Returns
    -------
    float or ndarray
        Effective conductivity σ_eff [S/m].

    References
    ----------
    [3] Springer Nature J. Mater. Sci. (2025) — RGO/MWCNT foams
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    """
    params = PERCOLATION_PARAMS[filler_type]
    phi_c  = params["phi_c"]   # percolation threshold (volume fraction)
    t      = params["t"]       # critical exponent
    sigma_0 = params["sigma_0"] # filler network conductivity [S/m]

    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    # Use np.maximum to clip (phi - phi_c) to zero before the power operation.
    # This avoids a RuntimeWarning from raising a negative number to a
    # non-integer exponent — numpy evaluates both branches of np.where before
    # masking, so the clamp is applied first.
    excess = np.maximum(phi - phi_c, 0.0)
    sigma = np.where(
        phi > phi_c,
        sigma_0 * excess ** t,
        1e-12   # essentially insulating below threshold
    )
    return sigma if sigma.size > 1 else float(sigma[0])


def get_conductivity_curve(filler_type, wt_pct_array=None):
    """
    Generate a conductivity vs. filler-loading curve for plotting.

    Converts weight percent to volume fraction internally, then applies
    the percolation power law.

    Parameters
    ----------
    filler_type : str
        Filler key from PERCOLATION_PARAMS.
    wt_pct_array : ndarray, optional
        Array of loading values in wt%. Defaults to 0–30 wt% with 300 points.

    Returns
    -------
    tuple
        (wt_pct_array, sigma_array, phi_c_wt) where:
        - wt_pct_array : ndarray of wt% values
        - sigma_array  : ndarray of σ_eff [S/m]
        - phi_c_wt     : percolation threshold converted back to wt%
                         (for marking on the plot)

    References
    ----------
    [3] Springer Nature J. Mater. Sci. (2025)
    """
    if wt_pct_array is None:
        wt_pct_array = np.linspace(0.0, 30.0, 300)

    params    = PERCOLATION_PARAMS[filler_type]
    rho_f     = params["rho_f"]
    phi_c     = params["phi_c"]

    # Convert wt% array to volume fractions
    phi_array = wt_to_vol_fraction(wt_pct_array, rho_f, RHO_MATRIX)

    # Compute conductivity
    sigma_array = conductivity_percolation(phi_array, filler_type)

    # Convert phi_c back to wt% for the marker on the plot
    # Inverse of wt_to_vol_fraction: w = phi * rho_m / (phi*rho_m + (1-phi)*rho_f)
    phi_c_wt = (phi_c * RHO_MATRIX) / (phi_c * RHO_MATRIX + (1.0 - phi_c) * rho_f) * 100.0

    return wt_pct_array, sigma_array, phi_c_wt


def percolation_summary():
    """
    Return a summary table of percolation parameters for all fillers.

    Returns
    -------
    list of dict
        Each dict has keys: filler, phi_c, phi_c_wt_approx, t, sigma_0.
    """
    rows = []
    for name, p in PERCOLATION_PARAMS.items():
        phi_c = p["phi_c"]
        rho_f = p["rho_f"]
        # Approximate wt% threshold
        phi_c_wt = (phi_c * RHO_MATRIX) / (phi_c * RHO_MATRIX + (1.0 - phi_c) * rho_f) * 100.0
        rows.append({
            "Filler":         p["label"],
            "phi_c (vol fr)": phi_c,
            "phi_c (wt%)":    round(phi_c_wt, 2),
            "Exponent t":     p["t"],
            "sigma_0 (S/m)":  p["sigma_0"],
        })
    return rows
