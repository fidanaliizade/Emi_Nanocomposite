"""
multilayer_tmm.py — Transfer Matrix Method (TMM) for Multilayer Shields

--- PHYSICS BACKGROUND ---

Real shields are rarely single-layer. Military armour uses a stack of layers,
each optimised for a different purpose:
    • Outer reflective layer (highly conductive) — reflects most EM energy.
    • Middle absorbing layer (lossy material)    — absorbs the rest.
    • Inner structural layer (stiff, lightweight) — maintains mechanical integrity.

The Transfer Matrix Method (TMM) handles this exactly. For each layer we build
a 2×2 matrix that describes how the electric (E) and magnetic (H) fields
propagate through it. Multiplying the matrices of all layers gives the full
system response in one step.

For a layer of thickness d, complex permittivity ε_c, complex permeability μ_c:

    k  = ω · sqrt(μ_c · ε_c)        (complex wavenumber)
    η  = sqrt(μ_c / ε_c)             (complex wave impedance)

    M_layer = [ cos(k·d)            j·η·sin(k·d)  ]
              [ j·sin(k·d)/η        cos(k·d)       ]

System matrix:  M = M_1 × M_2 × ... × M_N

Transmission amplitude (both media = free space, η₀):
    t = 2 / (M₁₁ + M₁₂/η₀ + η₀·M₂₁ + M₂₂)

    SE = −20·log10(|t|)   [dB]

References:
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
    [6] Wiley Polymer Composites (2025) — Structural design, 3D gradient shielding
"""

import numpy as np
from config import MU_0, EPS_0, ETA_0, MATERIALS, STACK_CONFIGS


# ---------------------------------------------------------------------------
# Helper: resolve layer parameters
# ---------------------------------------------------------------------------

def resolve_layer(layer_cfg):
    """
    Resolve a layer configuration dict to explicit (sigma, mu_r, eps_r).

    A layer dict may specify a 'material' key (looked up in MATERIALS) or
    provide sigma / mu_r / eps_r directly.

    Parameters
    ----------
    layer_cfg : dict
        Layer config dict. Must contain 'thickness' [m]. Either 'material'
        (string key in MATERIALS) or explicit 'sigma', 'mu_r', 'eps_r'.

    Returns
    -------
    dict
        Normalised layer dict with keys: name, thickness, sigma, mu_r, eps_r.
    """
    cfg = dict(layer_cfg)  # copy to avoid mutating original

    if "material" in cfg:
        mat = MATERIALS[cfg.pop("material")]
        cfg.setdefault("sigma",  mat["sigma"])
        cfg.setdefault("mu_r",   mat["mu_r"])
        cfg.setdefault("eps_r",  mat["eps_r"])

    return cfg


# ---------------------------------------------------------------------------
# Core TMM Functions
# ---------------------------------------------------------------------------

def layer_transfer_matrix(thickness, eps_c, mu_c, freq):
    """
    Build the 2×2 transfer matrix for a single homogeneous layer.

    Uses the standard characteristic-matrix formulation for normal-incidence
    plane waves (TE/TM equivalent at 0°).

    Parameters
    ----------
    thickness : float
        Layer thickness [m].
    eps_c : complex
        Complex permittivity [F/m] (includes conductivity loss term).
    mu_c : complex
        Complex permeability [H/m].
    freq : float
        Frequency [Hz].

    Returns
    -------
    ndarray, shape (2, 2), dtype complex
        Transfer matrix for this layer.

    References
    ----------
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
    """
    omega = 2.0 * np.pi * freq

    # Complex wavenumber k = ω · sqrt(μ · ε)
    # For a lossy medium, k has a non-zero imaginary part → attenuation
    k = omega * np.sqrt(mu_c * eps_c + 0j)

    # Complex wave impedance η = sqrt(μ / ε)
    eta = np.sqrt(mu_c / (eps_c + 0j))

    kd = k * thickness

    M = np.array([
        [np.cos(kd),               1j * eta * np.sin(kd)],
        [1j * np.sin(kd) / eta,    np.cos(kd)            ]
    ], dtype=complex)

    return M


def system_transfer_matrix(layers, freq):
    """
    Build the system transfer matrix by multiplying all layer matrices.

    The order of multiplication follows the order of layers (left to right =
    first layer the wave hits to last layer before exiting).

    Parameters
    ----------
    layers : list of dict
        Each dict must have: thickness [m], sigma [S/m], mu_r, eps_r.
        Use resolve_layer() first if using the STACK_CONFIGS shorthand.
    freq : float
        Frequency [Hz].

    Returns
    -------
    ndarray, shape (2, 2), dtype complex
        System transfer matrix M_total.

    References
    ----------
    [6] Wiley Polymer Composites (2025) — Structural design, 3D gradient shielding
    """
    omega = 2.0 * np.pi * freq
    M = np.eye(2, dtype=complex)  # Start with identity

    for layer in layers:
        lyr = resolve_layer(layer)

        # Complex permittivity: ε_c = ε₀·(ε_r − j·σ/(ω·ε₀))
        # The j·σ/ω term adds conduction loss on top of dielectric loss
        eps_c = EPS_0 * (lyr["eps_r"] - 1j * lyr["sigma"] / (omega * EPS_0))
        mu_c  = MU_0  * lyr["mu_r"]

        M_layer = layer_transfer_matrix(lyr["thickness"], eps_c, mu_c, freq)
        M = M @ M_layer  # matrix multiplication (left to right)

    return M


def compute_se_tmm(layers, freq):
    """
    Compute total SE [dB] for a multilayer stack using the TMM.

    Both input and output media are assumed to be free space (η₀ = 377 Ω).

    Transmission amplitude:
        t = 2 / (M₁₁ + M₁₂/η₀ + η₀·M₂₁ + M₂₂)

    SE = −20·log10(|t|)

    Parameters
    ----------
    layers : list of dict
        Layer stack (see system_transfer_matrix).
    freq : float or ndarray
        Frequency [Hz]. If an array, SE is computed at each frequency.

    Returns
    -------
    float or ndarray
        SE_total [dB]. Non-negative (clipped at 0).

    References
    ----------
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
    """
    freq = np.atleast_1d(np.asarray(freq, dtype=float))
    se_values = np.zeros(len(freq))

    for i, f in enumerate(freq):
        M = system_transfer_matrix(layers, f)
        # Transmission coefficient (both sides free space)
        t = 2.0 / (M[0, 0] + M[0, 1] / ETA_0 + ETA_0 * M[1, 0] + M[1, 1])
        se_values[i] = max(-20.0 * np.log10(np.abs(t)), 0.0)

    return se_values if se_values.size > 1 else float(se_values[0])


def compute_layer_contributions(layers, freq):
    """
    Compute SE contribution of each individual layer (single-layer equivalent).

    This is NOT the exact per-layer contribution in the stack (which requires
    decomposition of the system matrix), but the SE each layer would provide
    on its own. Useful for understanding which layer dominates.

    Parameters
    ----------
    layers : list of dict
        Layer stack.
    freq : float
        Frequency [Hz].

    Returns
    -------
    list of dict
        Each dict: {name, thickness, SE_single_layer}.
    """
    results = []
    for layer in layers:
        lyr = resolve_layer(layer)
        se  = compute_se_tmm([layer], freq)
        results.append({
            "name":             lyr.get("name", "Layer"),
            "thickness_mm":     lyr["thickness"] * 1e3,
            "SE_single_layer":  round(float(se), 2),
        })
    return results


def run_all_stacks(freq=10.0e9):
    """
    Run the TMM for all pre-defined stack configurations at a given frequency.

    Parameters
    ----------
    freq : float
        Frequency [Hz]. Default: 10 GHz (X-band centre).

    Returns
    -------
    dict
        {stack_name: {"SE_total": float, "layers": list of contribution dicts}}
    """
    results = {}
    for stack_name, layers in STACK_CONFIGS.items():
        se_total       = compute_se_tmm(layers, freq)
        contributions  = compute_layer_contributions(layers, freq)
        results[stack_name] = {
            "SE_total":   round(float(se_total), 2),
            "layers":     contributions,
        }
    return results
