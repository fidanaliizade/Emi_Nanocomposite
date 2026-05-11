"""
shielding_theory.py — Schelkunoff / Simon EMI Shielding Model

--- PHYSICS BACKGROUND ---

When an electromagnetic (EM) wave hits a conductive shield, three things happen:

  1. REFLECTION (SE_R): Part of the wave bounces back at the air-shield interface
     because the wave impedances are mismatched (free space ~377 Ω vs. shield).
     This is the dominant mechanism in highly conductive metals.

  2. ABSORPTION (SE_A): The portion that enters the shield loses energy
     exponentially as it travels through. The decay length is the skin depth (δ).
     Energy is converted to heat via eddy currents. This dominates in thick shields.

  3. MULTIPLE REFLECTIONS (SE_M): A correction for re-reflections between the
     two faces of the shield. It is negative (reduces SE) for very thin shields
     (t < δ) and negligible for thick shields (t >> δ).

Total SE  =  SE_R  +  SE_A  +  SE_M   [all in dB]

References:
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
"""

import numpy as np
from config import MU_0, EPS_0, ETA_0


# ---------------------------------------------------------------------------
# Core Physical Functions
# ---------------------------------------------------------------------------

def skin_depth(sigma, mu_r, freq):
    """
    Calculate the electromagnetic skin depth of a material.

    The skin depth (delta, δ) is the distance from the surface at which the
    amplitude of the EM wave has decayed to 1/e (~37%) of its surface value.
    A thin shield needs t >> δ for effective absorption.

    Formula:  δ = 1 / sqrt(π · f · μ₀ · μᵣ · σ)

    Parameters
    ----------
    sigma : float or ndarray
        Electrical conductivity of the composite [S/m].
    mu_r : float
        Relative magnetic permeability (dimensionless). Use 1.0 for most
        non-magnetic composites; > 1 for Fe3O4 or ferrite fillers.
    freq : float or ndarray
        Frequency [Hz].

    Returns
    -------
    float or ndarray
        Skin depth δ [m]. Smaller δ means more attenuation per unit thickness.

    References
    ----------
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    """
    # omega = 2*pi*f; skin depth derived from Maxwell's equations for a
    # good conductor: δ = sqrt(2 / (omega * mu * sigma))
    omega = 2.0 * np.pi * freq
    return np.sqrt(2.0 / (omega * MU_0 * mu_r * sigma))


def intrinsic_impedance(sigma, mu_r, freq):
    """
    Calculate the complex wave (intrinsic) impedance of a conducting medium.

    For a good conductor, the wave impedance is complex:
        η_s = (1 + j) · sqrt(ω·μ / (2·σ))   =   (1 + j) / (σ·δ)

    This is much smaller than the free-space impedance η₀ ≈ 377 Ω, which
    is WHY good conductors reflect most of the incoming EM wave.

    Parameters
    ----------
    sigma : float
        Conductivity [S/m].
    mu_r : float
        Relative permeability.
    freq : float
        Frequency [Hz].

    Returns
    -------
    complex
        Wave impedance η_s [Ω].

    References
    ----------
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
    """
    # General formula: η_s = sqrt(j·ω·μ / σ)  (valid for σ >> ω·ε₀)
    omega = 2.0 * np.pi * freq
    return np.sqrt(1j * omega * MU_0 * mu_r / sigma)


# ---------------------------------------------------------------------------
# SE Components
# ---------------------------------------------------------------------------

def SE_reflection(sigma, mu_r, freq):
    """
    Calculate shielding effectiveness due to reflection [dB].

    This is the impedance-mismatch loss at the first surface of the shield.
    Because the shield's wave impedance (η_s) is much smaller than free space
    (η₀ = 377 Ω), most of the EM power is reflected back to the source.

    Formula (Schelkunoff):
        SE_R = 20 · log10( η₀ / (4 · |η_s|) )

    For a fixed frequency, SE_R increases as conductivity increases and
    decreases as frequency increases (because δ grows → |η_s| grows).

    Parameters
    ----------
    sigma : float or ndarray
        Conductivity [S/m].
    mu_r : float
        Relative permeability.
    freq : float or ndarray
        Frequency [Hz].

    Returns
    -------
    float or ndarray
        SE_R [dB]. Typically 20–80 dB for common conductive composites.

    References
    ----------
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
    """
    eta_s = intrinsic_impedance(sigma, mu_r, freq)
    # |η_s| for a good conductor = sqrt(2)/(σ·δ) = sqrt(ω·μ/(2·σ))
    return 20.0 * np.log10(ETA_0 / (4.0 * np.abs(eta_s)))


def SE_absorption(sigma, mu_r, freq, thickness):
    """
    Calculate shielding effectiveness due to absorption [dB].

    As the EM wave penetrates the shield it attenuates exponentially.
    The absorption SE is directly proportional to the number of skin depths
    the shield contains (t / δ).

    Formula:
        SE_A = 8.686 · (t / δ)    [dB]

    The factor 8.686 = 20 · log10(e) converts nepers to decibels.

    Parameters
    ----------
    sigma : float or ndarray
        Conductivity [S/m].
    mu_r : float
        Relative permeability.
    freq : float or ndarray
        Frequency [Hz].
    thickness : float
        Shield thickness [m].

    Returns
    -------
    float or ndarray
        SE_A [dB]. Always ≥ 0.

    References
    ----------
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    """
    delta = skin_depth(sigma, mu_r, freq)
    return 8.686 * thickness / delta


def SE_multiple_reflection(sigma, mu_r, freq, thickness):
    """
    Calculate the multiple-reflection correction term [dB].

    When a wave bounces back and forth between the two faces of the shield,
    the re-reflections interfere. For thick shields (t >> δ) this correction
    is negligible (≈ 0). For very thin shields (t < δ) it is negative,
    meaning the actual SE is less than SE_R + SE_A predicts.

    Formula:
        SE_M = 20 · log10 |1 − exp(−2(1+j)·t/δ)|

    Parameters
    ----------
    sigma : float or ndarray
        Conductivity [S/m].
    mu_r : float
        Relative permeability.
    freq : float or ndarray
        Frequency [Hz].
    thickness : float
        Shield thickness [m].

    Returns
    -------
    float or ndarray
        SE_M [dB]. Typically ≤ 0 (reduces total SE for thin shields).

    References
    ----------
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
    """
    delta = skin_depth(sigma, mu_r, freq)
    # Complex exponential captures both amplitude decay and phase shift
    exponent = np.exp(-2.0 * (1.0 + 1j) * thickness / delta)
    return 20.0 * np.log10(np.abs(1.0 - exponent))


def SE_total(sigma, mu_r, freq, thickness):
    """
    Calculate total EMI shielding effectiveness [dB] via the Schelkunoff model.

    SE_Total = SE_Reflection + SE_Absorption + SE_Multiple_Reflection

    This is the most widely used analytical model for continuous conductive
    shields. It assumes a planar, homogeneous slab illuminated by a plane wave
    at normal incidence.

    Parameters
    ----------
    sigma : float or ndarray
        Composite electrical conductivity [S/m].
    mu_r : float
        Relative magnetic permeability.
    freq : float or ndarray
        Frequency [Hz].
    thickness : float
        Shield thickness [m].

    Returns
    -------
    float or ndarray
        SE_Total [dB]. Positive values mean attenuation (higher = better shield).

    Notes
    -----
    For highly conductive materials at mm thickness, the theoretical SE can
    exceed 100 dB. In practice, real-world shields are limited by gaps, seams,
    and apertures, so measured SE is often 20–80 dB.

    References
    ----------
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    [5] ScienceDirect (2025) — Theoretical models, absorption/reflection mechanisms
    """
    se_r = SE_reflection(sigma, mu_r, freq)
    se_a = SE_absorption(sigma, mu_r, freq, thickness)
    se_m = SE_multiple_reflection(sigma, mu_r, freq, thickness)
    return se_r + se_a + se_m


# ---------------------------------------------------------------------------
# Power Decomposition
# ---------------------------------------------------------------------------

def power_decomposition(sigma, mu_r, freq, thickness):
    """
    Decompose incident EM power into reflected (R), absorbed (A), and
    transmitted (T) fractions.

    By conservation of energy:   R + A + T = 1.0

    These are dimensionless fractions (not dB). They are useful for radar
    cross-section analysis and thermal management (absorption → heat).

    Parameters
    ----------
    sigma : float
        Conductivity [S/m].
    mu_r : float
        Relative permeability.
    freq : float
        Frequency [Hz].
    thickness : float
        Thickness [m].

    Returns
    -------
    tuple of float
        (R, A, T) — all in range [0, 1], summing to 1.0.

    References
    ----------
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    """
    eta_s = intrinsic_impedance(sigma, mu_r, freq)

    # Fresnel reflection coefficient at the first interface (air → shield)
    # r = (η_shield − η_air) / (η_shield + η_air)
    r_coeff = (eta_s - ETA_0) / (eta_s + ETA_0)

    # Reflectance: power fraction bounced back at the first surface
    R = float(np.abs(r_coeff) ** 2)

    # Transmittance: inferred from total SE
    se = SE_total(sigma, mu_r, freq, thickness)
    T = float(10 ** (-se / 10.0))
    T = np.clip(T, 0.0, 1.0 - R)

    # Absorptance: everything neither reflected nor transmitted
    A = float(np.clip(1.0 - R - T, 0.0, 1.0))

    return R, A, T
