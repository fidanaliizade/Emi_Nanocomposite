"""
config.py — Global Configuration, Material Database, and Frequency Bands

This file is the single source of truth for all material properties and
physical constants used across the project. Any time you want to add a new
material or change a property, this is the only file you need to edit.

Physical constants used throughout:
    MU_0  : Permeability of free space [H/m]
    EPS_0 : Permittivity of free space [F/m]
    ETA_0 : Wave impedance of free space [Ohm] = sqrt(MU_0 / EPS_0) ≈ 377 Ω

References:
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    [6] Wiley Polymer Composites (2025) — Structural design, 3D gradient shielding
"""

import numpy as np

# ---------------------------------------------------------------------------
# Physical Constants
# ---------------------------------------------------------------------------
MU_0  = 4.0 * np.pi * 1e-7   # Permeability of free space [H/m]
EPS_0 = 8.854187817e-12       # Permittivity of free space [F/m]
ETA_0 = np.sqrt(MU_0 / EPS_0) # Free-space wave impedance [Ohm] ≈ 376.73 Ω

# ---------------------------------------------------------------------------
# Material Database
# ---------------------------------------------------------------------------
# Each material is characterised by four electromagnetic / mechanical parameters:
#
#   sigma   : Effective electrical conductivity of the composite [S/m]
#             Higher → more absorption of EM waves.
#   mu_r    : Relative magnetic permeability (dimensionless).
#             > 1 for magnetic fillers (Fe3O4, ferrites).
#   eps_r   : Relative permittivity / dielectric constant (dimensionless).
#             High eps_r helps trap EM energy inside the shield.
#   density : Mass density of the composite [kg/m³].
#             Used to compute the areal density (weight per unit area).
#
# NOTE: These are *effective composite* properties (filler + matrix combined),
#       not properties of the raw filler alone.
MATERIALS = {
    "CNT_Epoxy": {
        "sigma":   1e4,    # S/m  — well above percolation, good conductor
        "mu_r":    1.0,    # non-magnetic
        "eps_r":   12.0,   # moderate dielectric constant
        "density": 1200,   # kg/m³
        "description": "Carbon Nanotube / Epoxy nanocomposite. "
                        "Excellent conductivity from a 3-D CNT network.",
    },
    "Graphene_PVDF": {
        "sigma":   5e3,
        "mu_r":    1.0,
        "eps_r":   15.0,
        "density": 1100,   # lightweight PVDF matrix
        "description": "Graphene / Polyvinylidene Fluoride (PVDF). "
                        "Good conductivity, lightweight, flexible.",
    },
    "MXene_PI": {
        "sigma":   8e3,
        "mu_r":    1.2,    # slight magnetic response from Ti
        "eps_r":   18.0,
        "density": 1300,
        "description": "Ti3C2Tx MXene / Polyimide. "
                        "State-of-the-art 2-D material shield. [Ref 1]",
    },
    "Fe3O4_Epoxy": {
        "sigma":   2e2,
        "mu_r":    5.0,    # strongly magnetic filler
        "eps_r":   10.0,
        "density": 1500,   # heavier due to iron oxide particles
        "description": "Iron Oxide (Fe3O4) / Epoxy. "
                        "Magnetic filler provides dual electric+magnetic loss.",
    },
    "PVDF_LiNbO3": {
        "sigma":   1e1,
        "mu_r":    3.0,
        "eps_r":   25.0,   # very high dielectric constant
        "density": 1400,
        "description": "PVDF / Lithium Niobate piezoelectric composite. "
                        "SET = 62.56 dB @ 8 GHz reported. [Ref 2]",
    },
    "RGO_MWCNT_EOC": {
        "sigma":   3e3,
        "mu_r":    1.1,
        "eps_r":   14.0,
        "density": 1050,   # lightest composite in the database
        "description": "Reduced Graphene Oxide / MWCNT / Ethylene-Octene Copolymer. "
                        "Percolation at ~3 wt%, foam morphology. [Ref 3]",
    },
}

# ---------------------------------------------------------------------------
# IEEE Microwave Frequency Bands
# ---------------------------------------------------------------------------
# These are the standard frequency ranges used in EMI shielding research.
# X-band is most common for military radar; Ka-band for millimeter-wave 5G.
FREQUENCY_BANDS = {
    "X_band":  (8.2e9,  12.4e9),   # 8.2 – 12.4 GHz
    "Ku_band": (12.4e9, 18.0e9),   # 12.4 – 18 GHz
    "Ka_band": (26.5e9, 40.0e9),   # 26.5 – 40 GHz
}

# Centre frequencies for quick single-point calculations
BAND_CENTRES = {
    "X_band":  10.0e9,
    "Ku_band": 15.0e9,
    "Ka_band": 33.0e9,
}

# ---------------------------------------------------------------------------
# Pre-defined Multilayer Stack Configurations (used by multilayer_tmm.py)
# ---------------------------------------------------------------------------
# Each layer dictionary must contain:
#   name      : human-readable label
#   thickness : layer thickness [m]
#   sigma     : conductivity [S/m]
#   mu_r      : relative permeability
#   eps_r     : relative permittivity
#
# 'material' key is a shortcut — the TMM module will look it up in MATERIALS.
STACK_CONFIGS = {
    "Military": [
        # Outer layer: highly conductive MXene foam reflects most EM energy
        {"name": "MXene Foam",     "thickness": 2e-3, "material": "MXene_PI"},
        # Middle layer: carbon fibre reinforced polymer absorbs remaining energy
        {"name": "Carbon Fibre",   "thickness": 3e-3,
         "sigma": 5e4, "mu_r": 1.0, "eps_r": 12.0},
        # Inner skin: thin epoxy seal, structural
        {"name": "Epoxy Skin",     "thickness": 1e-3,
         "sigma": 1e0, "mu_r": 1.0, "eps_r": 4.0},
    ],
    "Civilian": [
        # Outer coating: thin graphene film for primary shielding
        {"name": "Graphene Coat",  "thickness": 0.5e-3, "material": "Graphene_PVDF"},
        # Middle: piezoelectric PVDF film provides secondary absorption
        {"name": "PVDF Film",      "thickness": 1.0e-3, "material": "PVDF_LiNbO3"},
        # Core: structural foam (low conductivity, mostly transparent)
        {"name": "Foam Core",      "thickness": 5.0e-3,
         "sigma": 1e-3, "mu_r": 1.0, "eps_r": 1.2},
    ],
}

# ---------------------------------------------------------------------------
# Percolation Network Parameters (used by percolation.py)
# ---------------------------------------------------------------------------
# The power-law model:  sigma_eff = sigma_0 * (phi - phi_c)^t  for phi > phi_c
#
#   phi_c   : percolation threshold (volume fraction) — the critical filler
#             loading at which the composite transitions from insulator to conductor.
#   t       : critical exponent (dimensionless, typically 1.5 – 2.5)
#   sigma_0 : intrinsic conductivity of the filler network [S/m]
#   rho_f   : filler bulk density [kg/m³] — needed for wt% ↔ vol% conversion
PERCOLATION_PARAMS = {
    "CNT": {
        "phi_c": 0.003, "t": 2.0, "sigma_0": 1e6,
        "rho_f": 1800,  # MWCNT
        "color": "royalblue",
        "label": "Carbon Nanotube (CNT)",
    },
    "Graphene": {
        "phi_c": 0.005, "t": 1.8, "sigma_0": 1e6,
        "rho_f": 2200,
        "color": "seagreen",
        "label": "Graphene",
    },
    "MXene": {
        "phi_c": 0.008, "t": 2.1, "sigma_0": 8e5,
        "rho_f": 3800,  # Ti3C2Tx
        "color": "darkorange",
        "label": "MXene (Ti\u2083C\u2082T\u2093)",
    },
    "Carbon_Black": {
        "phi_c": 0.050, "t": 2.0, "sigma_0": 1e4,
        "rho_f": 1900,
        "color": "dimgray",
        "label": "Carbon Black",
    },
    "Fe3O4": {
        "phi_c": 0.120, "t": 1.5, "sigma_0": 25.0,
        "rho_f": 5200,
        "color": "firebrick",
        "label": "Fe\u2083O\u2084 Nanoparticles",
    },
}

# Matrix density for wt% → vol% conversions (epoxy baseline)
RHO_MATRIX = 1200.0  # kg/m³
