"""
optimizer.py — Multi-Objective Shield Design via Differential Evolution

--- PROBLEM STATEMENT ---

Design a composite shield that:
    (1) Achieves a minimum SE (civilian: ≥ 20 dB, military: ≥ 40 dB)
    (2) Minimises areal density  ρ_A = thickness × ρ_composite  [kg/m²]

This is a *constrained multi-objective* optimisation problem. We use
scipy's Differential Evolution (DE) — a gradient-free population-based
algorithm well-suited to:
    • Non-smooth, non-convex objective landscapes (like percolation)
    • Bound-constrained problems
    • Relatively low-dimensional design spaces (here: 4 variables)

--- DESIGN VARIABLES ---

    x[0] : filler volume fraction  φ      [0.01, 0.40]
    x[1] : shield thickness        t [m]  [0.0005, 0.010]
    x[2] : relative permeability   μᵣ     [1.0, 10.0]
    x[3] : composite conductivity  σ [S/m] [1e2, 1e6]

--- OBJECTIVE ---

We use a *penalty-based* scalarisation to handle the SE constraint:
    f(x) = ρ_A(x) + α · max(0, SE_target − SE(x))²

where α is a large penalty coefficient. The Pareto front is traced
by running DE multiple times with varying target SE values (relaxing
or tightening the requirement), recording the optimal (SE, ρ_A) pairs.

References:
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
"""

import numpy as np
from scipy.optimize import differential_evolution

from modules.shielding_theory import SE_total as physics_SE


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BOUNDS = [
    (0.01,  0.40),      # x[0]: filler volume fraction
    (5e-4,  1e-2),      # x[1]: thickness [m]
    (1.0,   10.0),      # x[2]: relative permeability μᵣ
    (1e2,   1e6),       # x[3]: conductivity [S/m]
]

RHO_FILLER  = 2000.0   # kg/m³ — average filler density (CNT/graphene-like)
RHO_MATRIX  = 1200.0   # kg/m³ — epoxy matrix

PENALTY     = 500.0    # penalty weight for SE constraint violation

# ---------------------------------------------------------------------------
# Percolation parameters used to link phi → sigma in the Pareto front sweep
# (CNT/graphene-like generic filler)
# ---------------------------------------------------------------------------
_PERC_PHI_C  = 0.003
_PERC_T      = 2.0
_PERC_SIGMA0 = 1e6


def _sigma_from_phi(phi):
    """
    Derive composite conductivity from filler volume fraction via percolation.

    Used in the Pareto front sweep so that phi simultaneously controls
    areal density AND conductivity — creating a genuine weight vs. SE trade-off.

    Parameters
    ----------
    phi : float
        Filler volume fraction (0–1).

    Returns
    -------
    float
        Effective conductivity [S/m].
    """
    excess = max(phi - _PERC_PHI_C, 0.0)
    if excess > 0:
        return _PERC_SIGMA0 * excess ** _PERC_T
    return 1e-10   # below percolation — essentially insulating


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def areal_density(phi, thickness):
    """
    Compute the areal density (mass per unit area) of a composite shield.

    Areal density is the key figure of merit for weight-sensitive applications
    (aerospace, vehicle armour, wearable electronics).

    ρ_A = t · [φ · ρ_filler + (1−φ) · ρ_matrix]  [kg/m²]

    Parameters
    ----------
    phi : float
        Filler volume fraction (0–1).
    thickness : float
        Shield thickness [m].

    Returns
    -------
    float
        Areal density [kg/m²].
    """
    rho_composite = phi * RHO_FILLER + (1.0 - phi) * RHO_MATRIX
    return thickness * rho_composite


def se_from_params(x, freq=10.0e9):
    """
    Compute SE_total from the design vector x.

    Parameters
    ----------
    x : array-like, length 4
        [phi, thickness, mu_r, sigma]
    freq : float
        Operating frequency [Hz]. Default: 10 GHz.

    Returns
    -------
    float
        SE_total [dB], clipped to [0, 150].
    """
    phi, thickness, mu_r, sigma = x
    se = physics_SE(sigma, mu_r, freq, thickness)
    return float(np.clip(se, 0.0, 150.0))


def objective(x, target_se, freq=10.0e9):
    """
    Penalised objective function: minimise areal density + SE constraint penalty.

    The penalty term is quadratic in the SE shortfall, which provides a smooth
    gradient signal to the optimiser even when the constraint is not satisfied.

    Parameters
    ----------
    x : array-like, length 4
        Design vector [phi, thickness, mu_r, sigma].
    target_se : float
        Minimum required SE [dB].
    freq : float
        Operating frequency [Hz].

    Returns
    -------
    float
        Scalar objective to minimise (lower is better).
    """
    phi, thickness, mu_r, sigma = x
    se = se_from_params(x, freq)
    rho_a = areal_density(phi, thickness)

    # Quadratic penalty: zero if SE >= target, grows rapidly if below target
    shortfall = max(0.0, target_se - se)
    penalty_term = PENALTY * shortfall ** 2

    return rho_a + penalty_term


# ---------------------------------------------------------------------------
# Optimisation runs
# ---------------------------------------------------------------------------

def run_optimization(target="civilian", freq=10.0e9, seed=42):
    """
    Run Differential Evolution to find the minimum-weight shield design.

    For civilian applications the SE target is 20 dB (standard electronics
    shielding requirement); for military it is 40 dB (radar-resistant).

    Parameters
    ----------
    target : str
        'civilian' (SE ≥ 20 dB) or 'military' (SE ≥ 40 dB).
    freq : float
        Operating frequency [Hz].
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Optimal design parameters and achieved performance.

    References
    ----------
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    """
    target_se = 20.0 if target == "civilian" else 40.0

    result = differential_evolution(
        func=objective,
        bounds=BOUNDS,
        args=(target_se, freq),
        strategy="best1bin",
        maxiter=300,
        popsize=12,
        tol=1e-6,
        mutation=(0.5, 1.2),
        recombination=0.9,
        seed=seed,
        polish=True,
    )

    x_opt = result.x
    se_achieved   = se_from_params(x_opt, freq)
    rho_a_achieved = areal_density(x_opt[0], x_opt[1])

    return {
        "target":              target,
        "target_SE_dB":        target_se,
        "phi_opt":             round(x_opt[0], 4),
        "thickness_m":         round(x_opt[1], 6),
        "thickness_mm":        round(x_opt[1] * 1e3, 3),
        "mu_r_opt":            round(x_opt[2], 3),
        "sigma_opt_S_m":       round(x_opt[3], 1),
        "SE_achieved_dB":      round(se_achieved, 2),
        "areal_density_kg_m2": round(rho_a_achieved, 4),
        "constraint_met":      se_achieved >= target_se,
        "optimizer_success":   result.success,
    }


def compute_pareto_front(freq=10.0e9, n_points=25, seed=42):
    """
    Trace the Pareto front between SE and areal density.

    The front is generated by sweeping filler volume fraction (phi) and
    thickness simultaneously — both directly affect areal density, and phi
    also drives conductivity via the percolation power law.  This creates a
    genuine trade-off: increasing phi or thickness always raises both SE and
    weight.  mu_r is kept at 1.0 (non-magnetic, common case).

    For each combination, we compute (SE_total, areal_density).  Only
    Pareto-optimal points are retained: a design is Pareto-optimal if no
    other design achieves higher SE AND lower weight simultaneously.

    Parameters
    ----------
    freq : float
        Operating frequency [Hz].
    n_points : int
        Number of phi × thickness grid points (grid = n_points × n_points).
    seed : int
        Unused — kept for API consistency.

    Returns
    -------
    tuple
        (se_array, rho_array) — two ndarrays, Pareto-optimal pairs sorted by SE.

    References
    ----------
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
    """
    phi_grid = np.linspace(0.005, 0.35, n_points)
    t_grid   = np.linspace(5e-4,  8e-3, n_points)
    mu_r     = 1.5   # fixed: mild magnetic enhancement

    se_all  = []
    rho_all = []

    for phi in phi_grid:
        sigma = _sigma_from_phi(phi)
        for thick in t_grid:
            se  = float(np.clip(physics_SE(sigma, mu_r, freq, thick), 0, 120))
            rho = areal_density(phi, thick)
            se_all.append(se)
            rho_all.append(rho)

    se_all  = np.array(se_all)
    rho_all = np.array(rho_all)

    # Extract Pareto-optimal front:
    # A point i is Pareto-optimal if no point j has se_j >= se_i AND rho_j <= rho_i
    pareto_mask = np.ones(len(se_all), dtype=bool)
    for i in range(len(se_all)):
        for j in range(len(se_all)):
            if i != j and se_all[j] >= se_all[i] and rho_all[j] <= rho_all[i]:
                pareto_mask[i] = False
                break

    se_pareto  = se_all[pareto_mask]
    rho_pareto = rho_all[pareto_mask]

    # Sort by SE for a clean curve
    idx = np.argsort(se_pareto)
    return se_pareto[idx], rho_pareto[idx]
