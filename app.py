"""
app.py — Streamlit Web Interface

Run with:   streamlit run app.py

The app has one tab per simulation module. Each tab shows:
    - A brief physics explanation
    - Interactive controls (sliders, dropdowns)
    - Key numerical results
    - The relevant plot(s) from visualizer.py

Designed to be simple, clear, and easy to navigate for students
presenting or exploring the project results.

References:
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
"""

import os
import sys
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MATERIALS, FREQUENCY_BANDS, PERCOLATION_PARAMS, STACK_CONFIGS
from modules.shielding_theory import (
    SE_total, SE_reflection, SE_absorption, SE_multiple_reflection,
    skin_depth, power_decomposition,
)
from modules.effective_medium import emt_vs_loading, SHAPE_FACTORS
from modules.percolation import get_conductivity_curve, percolation_summary
from modules.multilayer_tmm import compute_se_tmm, run_all_stacks, resolve_layer
from modules import visualizer

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EMI Nanocomposite Explorer",
    page_icon="🛡",
    layout="wide",
)

st.title("EMI Nanocomposite Materials Explorer")
st.caption(
    "Modeling and Design of Nanocomposite Materials "
    "for Protection from Electromagnetic Radiation"
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tabs = st.tabs([
    "1 · Shielding Theory",
    "2 · Effective Medium",
    "3 · Percolation",
    "4 · Multilayer TMM",
    "5 · ML Predictor",
    "6 · Optimizer",
    "7 · About",
])

# ===========================================================================
# TAB 1 — Shielding Theory
# ===========================================================================
with tabs[0]:
    st.header("Shielding Theory — Schelkunoff Model")
    st.info(
        "**Physics:** SE_Total = SE_Reflection + SE_Absorption + SE_Multiple_Reflection. "
        "The shield works by reflecting EM energy at its surface (impedance mismatch) "
        "and absorbing the rest as heat (eddy currents). "
        "Use the controls to explore how each material performs across the frequency spectrum."
    )

    col_ctrl, col_plot = st.columns([1, 2])

    with col_ctrl:
        mat_name  = st.selectbox("Material", list(MATERIALS.keys()))
        thickness = st.slider("Thickness (mm)", 0.5, 10.0, 2.0, 0.1) * 1e-3
        freq_sel  = st.slider("Single-point frequency (GHz)", 1.0, 40.0, 10.0, 0.5) * 1e9

    mat = MATERIALS[mat_name]
    freq_range = np.linspace(1e9, 40e9, 300)

    # Metrics at selected frequency
    se_r  = SE_reflection(mat["sigma"], mat["mu_r"], freq_sel)
    se_a  = SE_absorption(mat["sigma"], mat["mu_r"], freq_sel, thickness)
    se_m  = SE_multiple_reflection(mat["sigma"], mat["mu_r"], freq_sel, thickness)
    se_t  = min(se_r + se_a + se_m, 100.0)
    delta = skin_depth(mat["sigma"], mat["mu_r"], freq_sel) * 1e6
    R, A, T = power_decomposition(mat["sigma"], mat["mu_r"], freq_sel, thickness)

    with col_ctrl:
        st.markdown("---")
        st.markdown(f"**Skin depth δ** = {delta:.2f} μm")
        st.metric("SE_Reflection",        f"{se_r:.2f} dB")
        st.metric("SE_Absorption",        f"{se_a:.2f} dB")
        st.metric("SE_Multiple Refl.",    f"{se_m:.2f} dB")
        st.metric("SE_Total (capped 100 dB)", f"{se_t:.2f} dB")
        st.markdown(f"Power: R={R:.3f}  A={A:.3f}  T={T:.2e}")

    with col_plot:
        fig = visualizer.plot_SE_vs_frequency(MATERIALS, freq_range, thickness)
        st.pyplot(fig)
        plt.close("all")


# ===========================================================================
# TAB 2 — Effective Medium Theory
# ===========================================================================
with tabs[1]:
    st.header("Effective Medium Theory")
    st.info(
        "**Physics:** A nanocomposite is a mixture — EMT predicts its *effective* "
        "conductivity from the properties of the filler and matrix. "
        "Maxwell-Garnett is best for dilute dispersions; Bruggeman is more "
        "accurate near the percolation threshold."
    )

    col_ctrl2, col_plot2 = st.columns([1, 2])

    with col_ctrl2:
        filler_sigma = st.select_slider(
            "Filler conductivity (S/m)",
            options=[1e4, 1e5, 1e6], value=1e6,
            format_func=lambda x: f"{x:.0e}",
        )
        filler_rho = st.number_input("Filler density (kg/m³)", 1000, 6000, 2200, 100)
        shape      = st.selectbox("Filler shape", list(SHAPE_FACTORS.keys()))
        L          = SHAPE_FACTORS[shape]
        st.caption(f"Depolarization factor L = {L:.3f}")

    wt_arr = np.linspace(0, 40, 200)
    mg_sig, bg_sig = emt_vs_loading(
        1e-12, filler_sigma, filler_rho, wt_arr, L=L
    )

    with col_plot2:
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.semilogy(wt_arr, mg_sig, label="Maxwell-Garnett", color="#1f77b4", lw=2)
        ax2.semilogy(wt_arr, bg_sig, label="Bruggeman",       color="#ff7f0e", lw=2, ls="--")
        ax2.set_xlabel("Filler Loading (wt%)")
        ax2.set_ylabel("Effective Conductivity (S/m)")
        ax2.set_title(f"EMT — Effective Conductivity vs Loading  [{shape} filler]")
        ax2.legend()
        ax2.grid(True, which="both", alpha=0.3)
        ax2.set_xlim(0, 40)
        st.pyplot(fig2)
        plt.close("all")

    with col_ctrl2:
        # Show values at 10 wt%
        idx10 = np.argmin(np.abs(wt_arr - 10))
        st.markdown("---")
        st.markdown(f"**At 10 wt%:**")
        st.markdown(f"MG σ = {mg_sig[idx10]:.3e} S/m")
        st.markdown(f"BG σ = {bg_sig[idx10]:.3e} S/m")


# ===========================================================================
# TAB 3 — Percolation
# ===========================================================================
with tabs[2]:
    st.header("Percolation Network Model")
    st.info(
        "**Physics:** Below the percolation threshold φ_c, filler particles are "
        "isolated → composite is an insulator. Above φ_c, they form a connected "
        "network → composite becomes conductive. The sharp 'knee' in each curve "
        "marks the threshold. High-aspect-ratio fillers (CNT, graphene) percolate "
        "at very low loading because they overlap more easily."
    )

    # Multiselect
    all_fillers = list(PERCOLATION_PARAMS.keys())
    selected = st.multiselect("Select fillers to display", all_fillers, default=all_fillers)

    if selected:
        fig3 = visualizer.plot_percolation_curves(selected)
        st.pyplot(fig3)
        plt.close("all")

    # Summary table
    st.subheader("Percolation Parameters")
    summary = percolation_summary()
    import pandas as pd
    st.dataframe(pd.DataFrame(summary), use_container_width=True)


# ===========================================================================
# TAB 4 — Multilayer TMM
# ===========================================================================
with tabs[3]:
    st.header("Transfer Matrix Method — Multilayer Stacks")
    st.info(
        "**Physics:** The TMM multiplies 2×2 matrices for each layer to compute "
        "the total transmission coefficient of the stack. Combining layers with "
        "different properties (reflection + absorption + structural) achieves "
        "much higher SE than any single layer alone."
    )

    col_t4a, col_t4b = st.columns([1, 2])

    with col_t4a:
        stack_choice = st.radio("Stack configuration", list(STACK_CONFIGS.keys()))
        freq_tmm = st.slider("Frequency (GHz)", 1.0, 40.0, 10.0, 0.5) * 1e9

    stack_results = run_all_stacks(freq=freq_tmm)

    with col_t4a:
        st.markdown("---")
        res = stack_results[stack_choice]
        st.metric("Total SE", f"{res['SE_total']:.2f} dB")
        st.markdown("**Layer breakdown:**")
        for lyr in res["layers"]:
            st.markdown(f"- {lyr['name']} ({lyr['thickness_mm']:.1f} mm): "
                        f"{lyr['SE_single_layer']:.1f} dB")

    with col_t4b:
        fig4 = visualizer.plot_multilayer_comparison(stack_results)
        st.pyplot(fig4)
        plt.close("all")

    # SE vs frequency for selected stack
    freq_sweep = np.linspace(1e9, 40e9, 200)
    se_sweep   = compute_se_tmm(STACK_CONFIGS[stack_choice], freq_sweep)
    fig4b, ax4b = plt.subplots(figsize=(8, 3.5))
    ax4b.plot(freq_sweep / 1e9, se_sweep, color="#1f4e79", lw=2)
    ax4b.set_xlabel("Frequency (GHz)")
    ax4b.set_ylabel("SE_Total (dB)")
    ax4b.set_title(f"{stack_choice} Stack — SE vs Frequency")
    ax4b.axhline(20, color="steelblue", ls="--", label="20 dB")
    ax4b.axhline(40, color="firebrick", ls="--", label="40 dB")
    ax4b.legend()
    ax4b.grid(True, alpha=0.3)
    st.pyplot(fig4b)
    plt.close("all")


# ===========================================================================
# TAB 5 — ML Predictor
# ===========================================================================
with tabs[4]:
    st.header("Machine Learning SE Predictor")
    st.info(
        "**Approach:** A synthetic dataset (500 samples) is generated from physics. "
        "Three models are trained: RandomForest, GradientBoosting, and SVR. "
        "Their predictions are combined in a weighted ensemble (weights ∝ CV R²). "
        "**Reference:** Shi et al. (2025), Chem. Eng. Journal 521, 166285."
    )

    @st.cache_data(show_spinner="Training ML ensemble ...")
    def _run_ml():
        from modules.ml_predictor import run_ml_pipeline
        return run_ml_pipeline(n_samples=500, seed=42)

    pipeline = _run_ml()

    col5a, col5b = st.columns(2)

    with col5a:
        st.subheader("Model Performance")
        st.metric("Ensemble R²",   str(pipeline["R2"]))
        st.metric("Ensemble RMSE", f"{pipeline['RMSE']} dB")

        st.subheader("Cross-Validation R²")
        for m, s in pipeline["cv_R2"].items():
            st.markdown(f"- **{m}**: {s:.4f}")

        st.subheader("Ensemble Weights")
        for m, w in pipeline["weights"].items():
            st.progress(float(w), text=f"{m}: {w:.3f}")

    with col5b:
        fig5a = visualizer.plot_predicted_vs_actual(
            pipeline["y_test"], pipeline["y_pred"],
            pipeline["R2"],     pipeline["RMSE"])
        st.pyplot(fig5a)
        plt.close("all")

    fig5b = visualizer.plot_feature_importance(
        pipeline["importances"], pipeline["feature_names"])
    st.pyplot(fig5b)
    plt.close("all")


# ===========================================================================
# TAB 6 — Optimizer
# ===========================================================================
with tabs[5]:
    st.header("Multi-Objective Optimizer")
    st.info(
        "**Approach:** Differential Evolution minimises areal density (kg/m²) "
        "subject to an SE constraint. The Pareto front shows every optimal "
        "trade-off: you cannot get higher SE without adding weight."
    )

    @st.cache_data(show_spinner="Running optimiser (may take ~60 s) ...")
    def _run_opt():
        from modules.optimizer import run_optimization, compute_pareto_front
        civ = run_optimization("civilian", freq=10e9)
        mil = run_optimization("military", freq=10e9)
        se_p, rho_p = compute_pareto_front(freq=10e9, n_points=20)
        return civ, mil, se_p, rho_p

    civ, mil, se_p, rho_p = _run_opt()

    col6a, col6b = st.columns(2)

    with col6a:
        st.subheader("Civilian (SE ≥ 20 dB)")
        st.metric("SE achieved",   f"{civ['SE_achieved_dB']:.2f} dB")
        st.metric("Areal density", f"{civ['areal_density_kg_m2']:.4f} kg/m²")
        st.metric("Thickness",     f"{civ['thickness_mm']:.3f} mm")
        st.metric("Conductivity",  f"{civ['sigma_opt_S_m']:.1f} S/m")
        st.metric("φ optimal",     f"{civ['phi_opt']:.4f}")
        st.metric("Constraint met?", "Yes" if civ["constraint_met"] else "No")

    with col6b:
        st.subheader("Military (SE ≥ 40 dB)")
        st.metric("SE achieved",   f"{mil['SE_achieved_dB']:.2f} dB")
        st.metric("Areal density", f"{mil['areal_density_kg_m2']:.4f} kg/m²")
        st.metric("Thickness",     f"{mil['thickness_mm']:.3f} mm")
        st.metric("Conductivity",  f"{mil['sigma_opt_S_m']:.1f} S/m")
        st.metric("φ optimal",     f"{mil['phi_opt']:.4f}")
        st.metric("Constraint met?", "Yes" if mil["constraint_met"] else "No")

    fig6 = visualizer.plot_pareto_front(se_p, rho_p, civ, mil)
    st.pyplot(fig6)
    plt.close("all")


# ===========================================================================
# TAB 7 — About
# ===========================================================================
with tabs[6]:
    st.header("About This Project")
    st.markdown("""
### Modeling and Design of Nanocomposite Materials for the Protection of Military and Civilian Equipment from Electromagnetic Radiation

This project implements a complete physics-based and data-driven simulation
pipeline for EMI shielding nanocomposite design.

---

#### Modules

| # | Module | Method |
|---|--------|--------|
| 1 | Shielding Theory | Schelkunoff/Simon analytical model |
| 2 | Effective Medium | Maxwell-Garnett & Bruggeman mixing rules |
| 3 | Percolation | Power-law conductivity model |
| 4 | Multilayer TMM | Transfer Matrix Method |
| 5 | ML Predictor | RandomForest + GradientBoosting + SVR ensemble |
| 6 | Optimizer | Differential Evolution (scipy) |

---

#### Scientific References

1. **Shi et al. (2025)** — *Chem. Eng. Journal 521, 166285* — ML ensemble EMI prediction
2. **ACS Appl. Electronic Materials (2025)** — PVDF/LiNbO3, SE = 62.56 dB @ 8 GHz
3. **Springer Nature J. Mater. Sci. (2025)** — RGO/MWCNT foams, percolation at 3 wt%
4. **ACS Omega (2022)** — Polymer nanocomposite EMI shielding review
5. **ScienceDirect (2025)** — Theoretical models, absorption/reflection mechanisms
6. **Wiley Polymer Composites (2025)** — Structural design, 3D gradient shielding

---

#### Running the full simulation

```bash
pip install -r requirements.txt
python main.py       # full CLI simulation
streamlit run app.py # this web interface
```
""")
