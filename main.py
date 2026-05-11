"""
main.py — Orchestrator for EMI Nanocomposite Shielding Project

Run this file to execute all six simulation modules in sequence:

    python main.py

Each module prints a clear section header, runs its computation,
prints key results, and saves plots to outputs/figures/.

References cited throughout:
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    [2] ACS Appl. Electronic Materials (2025) — PVDF/LiNbO3
    [3] Springer Nature J. Mater. Sci. (2025) — RGO/MWCNT foams
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    [5] ScienceDirect (2025) — Theoretical models
    [6] Wiley Polymer Composites (2025) — Structural design
"""

import os
import sys
import numpy as np

# Ensure the project root is on the Python path when run from any directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MATERIALS, FREQUENCY_BANDS, BAND_CENTRES, PERCOLATION_PARAMS

from modules.shielding_theory import (
    SE_total, SE_reflection, SE_absorption,
    SE_multiple_reflection, skin_depth, power_decomposition,
)
from modules.effective_medium  import emt_vs_loading, SHAPE_FACTORS
from modules.percolation        import get_conductivity_curve, percolation_summary
from modules.multilayer_tmm     import run_all_stacks, compute_se_tmm
from modules.ml_predictor       import run_ml_pipeline
from modules.optimizer          import run_optimization, compute_pareto_front
from modules import visualizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

THICK    = 2e-3      # default thickness: 2 mm
FREQ_REF = 10.0e9   # X-band centre: 10 GHz

def _header(title):
    """Print a formatted section header."""
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def _table(rows, col_widths=None):
    """Print a simple ASCII table from a list of row-tuples."""
    if not rows:
        return
    headers = rows[0]
    data    = rows[1:]
    if col_widths is None:
        col_widths = [max(len(str(r[c])) for r in rows) + 2
                      for c in range(len(headers))]
    header_str = "  ".join(str(h).ljust(w) for h, w in zip(headers, col_widths))
    print(header_str)
    print("  " + "-" * (sum(col_widths) + 2 * (len(col_widths) - 1)))
    for row in data:
        print("  " + "  ".join(str(v).ljust(w) for v, w in zip(row, col_widths)))


# ============================================================
# MODULE 1 — SHIELDING THEORY (Schelkunoff Model)
# ============================================================
def run_module_1():
    _header("MODULE 1 — SHIELDING THEORY (Schelkunoff / Simon Model)")

    print(f"\n  Thickness = {THICK*1e3:.1f} mm   |   Frequency = {FREQ_REF/1e9:.1f} GHz\n")

    rows = [("Material", "σ (S/m)", "δ (μm)", "SE_R (dB)", "SE_A (dB)", "SE_M (dB)", "SE_Total (dB)")]
    for name, mat in MATERIALS.items():
        s   = mat["sigma"]
        mu  = mat["mu_r"]
        dlt = skin_depth(s, mu, FREQ_REF) * 1e6
        r   = SE_reflection(s, mu, FREQ_REF)
        a   = SE_absorption(s, mu, FREQ_REF, THICK)
        m   = SE_multiple_reflection(s, mu, FREQ_REF, THICK)
        tot = min(r + a + m, 100.0)  # cap at 100 for display
        rows.append((name, f"{s:.0e}", f"{dlt:.1f}", f"{r:.1f}",
                     f"{a:.1f}", f"{m:.1f}", f"{tot:.1f}"))

    _table(rows, col_widths=[18, 10, 10, 11, 11, 11, 14])

    print("\n  Power decomposition at 10 GHz, 2 mm (MXene_PI):")
    R, A, T = power_decomposition(
        MATERIALS["MXene_PI"]["sigma"], MATERIALS["MXene_PI"]["mu_r"],
        FREQ_REF, THICK)
    print(f"    Reflectance  R = {R:.4f}  ({R*100:.1f}%)")
    print(f"    Absorptance  A = {A:.4f}  ({A*100:.1f}%)")
    print(f"    Transmittance T = {T:.4e}  ({T*100:.4f}%)")

    # --- Plots ---
    freq_range = np.linspace(1e9, 40e9, 400)

    print("\n  Generating plots ...")
    visualizer.plot_SE_vs_frequency(MATERIALS, freq_range, THICK)
    visualizer.plot_SE_heatmap(
        MATERIALS["MXene_PI"]["sigma"],
        MATERIALS["MXene_PI"]["mu_r"],
        freq_range,
        np.linspace(0.5e-3, 5e-3, 80),
    )
    print("  Saved: se_vs_frequency.png, se_heatmap.png")


# ============================================================
# MODULE 2 — EFFECTIVE MEDIUM THEORY
# ============================================================
def run_module_2():
    _header("MODULE 2 — EFFECTIVE MEDIUM THEORY (Maxwell-Garnett & Bruggeman)")

    wt_arr = np.linspace(0, 40, 200)
    print("\n  Effective conductivity vs loading — CNT filler in epoxy matrix:")
    print("  (Maxwell-Garnett  vs  Bruggeman self-consistent)\n")

    # CNT properties
    sigma_matrix = 1e-12   # insulating epoxy
    sigma_filler = 1e6     # CNT bulk conductivity
    rho_filler   = 1800    # kg/m³

    mg, bg = emt_vs_loading(
        sigma_matrix, sigma_filler, rho_filler,
        wt_arr, L=SHAPE_FACTORS["needle"]   # CNT = needle-like
    )

    # Print a few values
    print(f"  {'wt%':>5}  {'MG σ (S/m)':>14}  {'BG σ (S/m)':>14}")
    for wt, s_mg, s_bg in zip(wt_arr[::40], mg[::40], bg[::40]):
        print(f"  {wt:>5.1f}  {s_mg:>14.3e}  {s_bg:>14.3e}")

    print("\n  Filler shape depolarization factors:")
    for shape, L in SHAPE_FACTORS.items():
        print(f"    {shape:<8}  L = {L:.3f}")


# ============================================================
# MODULE 3 — PERCOLATION NETWORK MODEL
# ============================================================
def run_module_3():
    _header("MODULE 3 — PERCOLATION NETWORK MODEL")

    print("\n  Power law:  σ_eff = σ₀ · (φ − φ_c)^t  for  φ > φ_c\n")

    summary = percolation_summary()
    rows = [("Filler", "φ_c (vol)", "φ_c (wt%)", "t", "σ₀ (S/m)")]
    for r in summary:
        rows.append((
            r["Filler"],
            f"{r['phi_c (vol fr)']:.3f}",
            f"{r['phi_c (wt%)']:.2f}",
            r["Exponent t"],
            f"{r['sigma_0 (S/m)']:.0e}",
        ))
    _table(rows, col_widths=[28, 12, 12, 8, 14])

    print("\n  Generating percolation curves plot ...")
    visualizer.plot_percolation_curves()
    print("  Saved: percolation_curves.png")


# ============================================================
# MODULE 4 — MULTILAYER TRANSFER MATRIX METHOD
# ============================================================
def run_module_4():
    _header("MODULE 4 — MULTILAYER TRANSFER MATRIX METHOD (TMM)")

    print(f"\n  Frequency: {FREQ_REF/1e9:.1f} GHz (X-band centre)\n")

    stack_results = run_all_stacks(freq=FREQ_REF)

    for stack_name, res in stack_results.items():
        print(f"  Stack: {stack_name}   →   SE_total = {res['SE_total']:.2f} dB")
        for lyr in res["layers"]:
            print(f"    {lyr['name']:<20} {lyr['thickness_mm']:.1f} mm  "
                  f"SE (alone) = {lyr['SE_single_layer']:.2f} dB")
        print()

    print("  Generating multilayer comparison plot ...")
    visualizer.plot_multilayer_comparison(stack_results)
    print("  Saved: multilayer_comparison.png")

    # Also compute SE vs frequency for the military stack
    freq_range = np.linspace(1e9, 40e9, 200)
    from config import STACK_CONFIGS
    se_freq = compute_se_tmm(STACK_CONFIGS["Military"], freq_range)
    print(f"\n  Military stack SE range (1–40 GHz): "
          f"{se_freq.min():.1f} – {se_freq.max():.1f} dB")

    return stack_results


# ============================================================
# MODULE 5 — MACHINE LEARNING PREDICTOR
# ============================================================
def run_module_5():
    _header("MODULE 5 — MACHINE LEARNING SE PREDICTOR (Ensemble)")

    print("\n  Reference: Shi et al. (2025), Chem. Eng. Journal 521, 166285 [Ref 1]\n")

    pipeline = run_ml_pipeline(n_samples=500, seed=42)

    print("\n  Cross-validation R² scores:")
    for model, score in pipeline["cv_R2"].items():
        print(f"    {model:<22}: {score:.4f}")

    print("\n  Ensemble weights (proportional to CV R²):")
    for model, w in pipeline["weights"].items():
        print(f"    {model:<22}: {w:.4f}")

    print(f"\n  Test-set performance:  R² = {pipeline['R2']:.4f}  |  "
          f"RMSE = {pipeline['RMSE']:.4f} dB")

    print("\n  Generating ML plots ...")
    visualizer.plot_predicted_vs_actual(
        pipeline["y_test"], pipeline["y_pred"],
        pipeline["R2"],     pipeline["RMSE"])
    visualizer.plot_feature_importance(
        pipeline["importances"], pipeline["feature_names"])
    print("  Saved: ml_predicted_vs_actual.png, feature_importance.png")

    return pipeline


# ============================================================
# MODULE 6 — DIFFERENTIAL EVOLUTION OPTIMIZER
# ============================================================
def run_module_6():
    _header("MODULE 6 — MULTI-OBJECTIVE OPTIMIZER (Differential Evolution)")

    print("\n  Objective: minimise areal density  s.t.  SE ≥ target\n")

    print("  Running civilian optimisation (SE ≥ 20 dB) ...")
    civ = run_optimization(target="civilian", freq=FREQ_REF)
    print(f"  Civilian optimal:")
    print(f"    φ_opt        = {civ['phi_opt']:.4f}  (vol. fraction)")
    print(f"    thickness    = {civ['thickness_mm']:.3f} mm")
    print(f"    μᵣ           = {civ['mu_r_opt']:.2f}")
    print(f"    σ            = {civ['sigma_opt_S_m']:.1f} S/m")
    print(f"    SE achieved  = {civ['SE_achieved_dB']:.2f} dB  "
          f"({'OK' if civ['constraint_met'] else 'NOT MET'})")
    print(f"    Areal density= {civ['areal_density_kg_m2']:.4f} kg/m²")

    print("\n  Running military optimisation (SE ≥ 40 dB) ...")
    mil = run_optimization(target="military", freq=FREQ_REF)
    print(f"  Military optimal:")
    print(f"    φ_opt        = {mil['phi_opt']:.4f}")
    print(f"    thickness    = {mil['thickness_mm']:.3f} mm")
    print(f"    μᵣ           = {mil['mu_r_opt']:.2f}")
    print(f"    σ            = {mil['sigma_opt_S_m']:.1f} S/m")
    print(f"    SE achieved  = {mil['SE_achieved_dB']:.2f} dB  "
          f"({'OK' if mil['constraint_met'] else 'NOT MET'})")
    print(f"    Areal density= {mil['areal_density_kg_m2']:.4f} kg/m²")

    print("\n  Computing Pareto front (this may take ~30 s) ...")
    se_pareto, rho_pareto = compute_pareto_front(freq=FREQ_REF, n_points=20)

    print("  Generating Pareto front plot ...")
    visualizer.plot_pareto_front(se_pareto, rho_pareto, civ, mil)
    print("  Saved: pareto_front.png")

    return civ, mil


# ============================================================
# SUMMARY TABLE + RECOMMENDATIONS
# ============================================================
def print_summary(civ_result, mil_result):
    _header("SUMMARY — SE at X-band (10 GHz), thickness = 2 mm")

    rows = [("Material", "σ (S/m)", "ρ (kg/m³)", "SE (dB)", "ρ_A (kg/m²)")]
    best_se       = -1
    best_se_name  = ""
    best_lite_se  = -1
    best_lite_name = ""

    for name, mat in MATERIALS.items():
        se    = min(SE_total(mat["sigma"], mat["mu_r"], FREQ_REF, THICK), 100.0)
        rho_a = THICK * mat["density"]
        rows.append((name, f"{mat['sigma']:.0e}", mat["density"],
                     f"{se:.1f}", f"{rho_a:.3f}"))
        if se > best_se:
            best_se, best_se_name = se, name
        # Lightweight efficiency: SE / areal density
        eff = se / rho_a
        if eff > best_lite_se:
            best_lite_se, best_lite_name = eff, name

    _table(rows, col_widths=[18, 10, 12, 10, 14])

    print()
    print("  RECOMMENDATIONS:")
    print(f"    Best material for military use  : {best_se_name}  "
          f"(highest SE at 2 mm)")
    # Civilian: balance SE >= 20 dB AND low weight
    civ_candidates = {
        n: MATERIALS[n] for n in MATERIALS
        if min(SE_total(MATERIALS[n]["sigma"], MATERIALS[n]["mu_r"],
                        FREQ_REF, THICK), 100) >= 20
    }
    best_civ = min(civ_candidates, key=lambda n: MATERIALS[n]["density"]) \
        if civ_candidates else best_lite_name

    print(f"    Best material for civilian use  : {best_civ}  "
          f"(SE ≥ 20 dB, lowest density)")
    print(f"    Best lightweight option         : {best_lite_name}  "
          f"(highest SE per kg/m²)")
    print()
    print(f"    Optimiser — civilian design     : {civ_result['thickness_mm']:.2f} mm, "
          f"σ = {civ_result['sigma_opt_S_m']:.0f} S/m, "
          f"SE = {civ_result['SE_achieved_dB']:.1f} dB, "
          f"ρ_A = {civ_result['areal_density_kg_m2']:.4f} kg/m²")
    print(f"    Optimiser — military design     : {mil_result['thickness_mm']:.2f} mm, "
          f"σ = {mil_result['sigma_opt_S_m']:.0f} S/m, "
          f"SE = {mil_result['SE_achieved_dB']:.1f} dB, "
          f"ρ_A = {mil_result['areal_density_kg_m2']:.4f} kg/m²")


# ============================================================
# RADAR CHART (uses visualizer directly)
# ============================================================
def run_radar_chart():
    _header("BONUS — Material Comparison Radar Chart")
    print("  Generating radar chart ...")
    visualizer.plot_radar_chart(MATERIALS, thickness=THICK, freq=FREQ_REF)
    print("  Saved: radar_chart.png")


# ============================================================
# MAIN ENTRY POINT
# ============================================================
if __name__ == "__main__":
    print()
    print("*" * 60)
    print("  EMI NANOCOMPOSITE SHIELDING — FULL SIMULATION")
    print("  University Research Project")
    print("*" * 60)

    run_module_1()
    run_module_2()
    run_module_3()
    stack_results = run_module_4()
    run_module_5()
    civ_result, mil_result = run_module_6()
    run_radar_chart()
    print_summary(civ_result, mil_result)

    print()
    print("=" * 60)
    print("  All plots saved to:  outputs/figures/")
    print("  Dataset saved to:    data/literature_dataset.csv")
    print("=" * 60)
    print()
