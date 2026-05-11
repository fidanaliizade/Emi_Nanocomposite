"""
visualizer.py — All Plotting Functions for the EMI Nanocomposite Project

Every plot in this project is generated here. Each function:
    - Creates a matplotlib figure
    - Saves it to outputs/figures/ at 300 dpi
    - Returns the figure object (so Streamlit can display it)

Colour scheme: professional blue-grey palette consistent across all plots.

References:
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    [6] Wiley Polymer Composites (2025) — Structural design, 3D gradient shielding
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe for Streamlit + main.py)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

from config import MATERIALS, FREQUENCY_BANDS, PERCOLATION_PARAMS
from modules.shielding_theory import SE_total, SE_reflection, SE_absorption, power_decomposition

# ---------------------------------------------------------------------------
# Shared setup
# ---------------------------------------------------------------------------
FIGURES_DIR = os.path.join("outputs", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

STYLE = {
    "figsize":   (9, 5),
    "dpi":       300,
    "fontsize":  11,
    "titlesize": 13,
    "grid_alpha": 0.3,
}

BAND_COLOURS = {
    "X_band":  "#d0e8ff",
    "Ku_band": "#d0ffd8",
    "Ka_band": "#ffd8d0",
}

MATERIAL_COLOURS = [
    "#1f77b4", "#ff7f0e", "#2ca02c",
    "#d62728", "#9467bd", "#8c564b",
]


def _save(fig, filename):
    """Save figure to outputs/figures/ and close it."""
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=STYLE["dpi"], bbox_inches="tight")
    return path


# ---------------------------------------------------------------------------
# 1. SE vs Frequency — multi-material line plot
# ---------------------------------------------------------------------------

def plot_SE_vs_frequency(materials_dict, freq_range, thickness,
                         filename="se_vs_frequency.png"):
    """
    Plot SE_total vs frequency for multiple materials with band shading.

    Parameters
    ----------
    materials_dict : dict
        Subset of MATERIALS (name → property dict).
    freq_range : ndarray
        Array of frequencies [Hz].
    thickness : float
        Shield thickness [m].
    filename : str
        Output filename.

    Returns
    -------
    matplotlib.figure.Figure

    References
    ----------
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    """
    fig, ax = plt.subplots(figsize=STYLE["figsize"])

    # Shade frequency bands
    for band_name, (f_lo, f_hi) in FREQUENCY_BANDS.items():
        ax.axvspan(f_lo / 1e9, f_hi / 1e9,
                   color=BAND_COLOURS[band_name], alpha=0.5, label=band_name)

    # Plot SE curve for each material
    freq_GHz = freq_range / 1e9
    for idx, (mat_name, mat) in enumerate(materials_dict.items()):
        se = SE_total(mat["sigma"], mat["mu_r"], freq_range, thickness)
        se = np.clip(se, 0, 100)   # cap for readability
        ax.plot(freq_GHz, se,
                color=MATERIAL_COLOURS[idx % len(MATERIAL_COLOURS)],
                linewidth=2.0, label=mat_name)

    # Civilian and military SE reference lines
    ax.axhline(20, color="steelblue",  linestyle="--", linewidth=1.2, label="Civilian min (20 dB)")
    ax.axhline(40, color="firebrick",  linestyle="--", linewidth=1.2, label="Military min (40 dB)")

    ax.set_xlabel("Frequency (GHz)", fontsize=STYLE["fontsize"])
    ax.set_ylabel("SE$_{Total}$ (dB)", fontsize=STYLE["fontsize"])
    ax.set_title(f"EMI Shielding Effectiveness vs Frequency  [t = {thickness*1e3:.1f} mm]",
                 fontsize=STYLE["titlesize"])
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(True, alpha=STYLE["grid_alpha"])
    ax.set_xlim(freq_GHz.min(), freq_GHz.max())
    ax.set_ylim(bottom=0)

    _save(fig, filename)
    return fig


# ---------------------------------------------------------------------------
# 2. SE Heatmap — thickness × frequency
# ---------------------------------------------------------------------------

def plot_SE_heatmap(sigma, mu_r, freq_range, thickness_range,
                    filename="se_heatmap.png"):
    """
    Plot a 2D heatmap of SE as a function of thickness and frequency.

    This visualises the design space: which combinations of thickness and
    frequency achieve the target SE? Useful for identifying the minimum
    thickness needed at a given frequency.

    Parameters
    ----------
    sigma : float
        Composite conductivity [S/m].
    mu_r : float
        Relative permeability.
    freq_range : ndarray
        Frequency array [Hz].
    thickness_range : ndarray
        Thickness array [m].
    filename : str
        Output filename.

    Returns
    -------
    matplotlib.figure.Figure
    """
    # Build 2-D SE matrix  [n_thick × n_freq]
    SE_matrix = np.zeros((len(thickness_range), len(freq_range)))
    for i, t in enumerate(thickness_range):
        SE_matrix[i, :] = np.clip(SE_total(sigma, mu_r, freq_range, t), 0, 100)

    fig, ax = plt.subplots(figsize=STYLE["figsize"])
    im = ax.pcolormesh(
        freq_range / 1e9, thickness_range * 1e3, SE_matrix,
        cmap="plasma", shading="auto", vmin=0, vmax=100,
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("SE$_{Total}$ (dB)", fontsize=STYLE["fontsize"])

    # Contour lines at civilian and military thresholds
    cs = ax.contour(freq_range / 1e9, thickness_range * 1e3, SE_matrix,
                    levels=[20, 40, 60, 80],
                    colors=["white"], linewidths=1.0, linestyles="--")
    ax.clabel(cs, fmt="%d dB", fontsize=8, inline=True)

    ax.set_xlabel("Frequency (GHz)", fontsize=STYLE["fontsize"])
    ax.set_ylabel("Thickness (mm)",  fontsize=STYLE["fontsize"])
    ax.set_title(f"SE Heatmap  [σ = {sigma:.0e} S/m, μᵣ = {mu_r}]",
                 fontsize=STYLE["titlesize"])
    ax.grid(False)

    _save(fig, filename)
    return fig


# ---------------------------------------------------------------------------
# 3. Percolation Curves — conductivity vs loading
# ---------------------------------------------------------------------------

def plot_percolation_curves(filler_types=None, filename="percolation_curves.png"):
    """
    Plot effective conductivity vs filler loading for multiple fillers.

    The sharp 'knee' in each curve marks the percolation threshold —
    the critical loading at which the composite becomes conductive.

    Parameters
    ----------
    filler_types : list of str, optional
        Filler keys from PERCOLATION_PARAMS. Defaults to all.
    filename : str
        Output filename.

    Returns
    -------
    matplotlib.figure.Figure

    References
    ----------
    [3] Springer Nature J. Mater. Sci. (2025) — RGO/MWCNT foams, percolation at 3 wt%
    """
    from modules.percolation import get_conductivity_curve

    if filler_types is None:
        filler_types = list(PERCOLATION_PARAMS.keys())

    fig, ax = plt.subplots(figsize=STYLE["figsize"])

    for filler in filler_types:
        params = PERCOLATION_PARAMS[filler]
        wt_arr, sigma_arr, phi_c_wt = get_conductivity_curve(filler)

        ax.semilogy(wt_arr, sigma_arr,
                    color=params["color"], linewidth=2.0,
                    label=params["label"])

        # Mark the percolation threshold with a vertical dashed line
        ax.axvline(phi_c_wt, color=params["color"],
                   linestyle=":", linewidth=1.2, alpha=0.8)

    ax.set_xlabel("Filler Loading (wt%)", fontsize=STYLE["fontsize"])
    ax.set_ylabel("Effective Conductivity (S/m)", fontsize=STYLE["fontsize"])
    ax.set_title("Percolation Network: Conductivity vs Filler Loading",
                 fontsize=STYLE["titlesize"])
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, which="both", alpha=STYLE["grid_alpha"])
    ax.set_xlim(0, 30)
    ax.set_ylim(1e-12, 1e7)

    # Annotation explaining the threshold
    ax.annotate("← percolation thresholds",
                xy=(1.0, 1e-3), fontsize=8, color="gray")

    _save(fig, filename)
    return fig


# ---------------------------------------------------------------------------
# 4. Radar (Spider) Chart — material comparison
# ---------------------------------------------------------------------------

def plot_radar_chart(materials_dict, thickness=2e-3, freq=10e9,
                     filename="radar_chart.png"):
    """
    Radar / spider chart comparing materials across 5 performance metrics.

    Axes (all normalised 0 → 1, higher = better):
        1. SE_total        — higher is better
        2. SE_Absorption   — fraction of SE due to absorption (absorption-dominated)
        3. SE_Reflection   — fraction of SE due to reflection
        4. Specific Shield — SE / areal density  (lightweight efficiency)
        5. Conductivity    — log-normalised

    Parameters
    ----------
    materials_dict : dict
        Material database subset.
    thickness : float
        Shield thickness [m].
    freq : float
        Frequency [Hz].
    filename : str
        Output filename.

    Returns
    -------
    matplotlib.figure.Figure

    References
    ----------
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
    """
    metrics_labels = [
        "SE Total", "Absorption\nDominated", "Reflection\nDominated",
        "Lightweight\nEfficiency", "Conductivity"
    ]
    n_metrics = len(metrics_labels)
    n_mats = len(materials_dict)

    # Collect raw values for each material
    raw = {m: {} for m in materials_dict}
    for name, mat in materials_dict.items():
        se   = float(np.clip(SE_total(mat["sigma"], mat["mu_r"], freq, thickness), 0, 100))
        se_r = float(np.clip(SE_reflection(mat["sigma"], mat["mu_r"], freq), 0, 100))
        se_a = float(np.clip(SE_absorption(mat["sigma"], mat["mu_r"], freq, thickness), 0, 100))
        rho_a = thickness * mat["density"]
        spec_se = se / rho_a if rho_a > 0 else 0.0
        log_sigma = np.log10(mat["sigma"] + 1e-10)

        raw[name] = {
            "SE_total":      se,
            "SE_abs_frac":   se_a / (se + 1e-10),   # fraction 0-1
            "SE_ref_frac":   se_r / (se + 1e-10),
            "specific_SE":   spec_se,
            "log_sigma":     log_sigma,
        }

    # Normalise each metric 0→1 across the set of materials
    keys = ["SE_total", "SE_abs_frac", "SE_ref_frac", "specific_SE", "log_sigma"]
    for k in keys:
        vals = [raw[m][k] for m in materials_dict]
        v_min, v_max = min(vals), max(vals)
        span = v_max - v_min if v_max > v_min else 1.0
        for m in materials_dict:
            raw[m][k + "_norm"] = (raw[m][k] - v_min) / span

    # Radar setup
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]   # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})

    for idx, (name, mat) in enumerate(materials_dict.items()):
        values = [raw[name][k + "_norm"] for k in keys]
        values += values[:1]  # close polygon
        ax.plot(angles, values,
                color=MATERIAL_COLOURS[idx % len(MATERIAL_COLOURS)],
                linewidth=2.0, label=name)
        ax.fill(angles, values,
                color=MATERIAL_COLOURS[idx % len(MATERIAL_COLOURS)],
                alpha=0.10)

    ax.set_thetagrids(np.degrees(angles[:-1]), metrics_labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Material Comparison Radar Chart",
                 fontsize=STYLE["titlesize"], pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)
    ax.grid(True, alpha=0.4)

    _save(fig, filename)
    return fig


# ---------------------------------------------------------------------------
# 5. Multilayer Comparison — bar chart
# ---------------------------------------------------------------------------

def plot_multilayer_comparison(stack_results, filename="multilayer_comparison.png"):
    """
    Bar chart comparing SE of different multilayer stack configurations.

    Also shows per-layer SE contribution (if a single-layer analysis is
    available) as a stacked bar.

    Parameters
    ----------
    stack_results : dict
        Output of multilayer_tmm.run_all_stacks().
        {stack_name: {"SE_total": float, "layers": [...]}}
    filename : str
        Output filename.

    Returns
    -------
    matplotlib.figure.Figure

    References
    ----------
    [6] Wiley Polymer Composites (2025) — Structural design, 3D gradient shielding
    """
    stack_names = list(stack_results.keys())
    se_totals   = [stack_results[s]["SE_total"] for s in stack_names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: total SE per stack
    colours = ["#1f4e79", "#2e7d32"]
    bars = axes[0].bar(stack_names, se_totals,
                       color=colours[:len(stack_names)], edgecolor="white",
                       linewidth=1.2, width=0.45)
    for bar, val in zip(bars, se_totals):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.5,
                     f"{val:.1f} dB",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")

    axes[0].axhline(20, color="steelblue", linestyle="--", label="Civilian 20 dB")
    axes[0].axhline(40, color="firebrick", linestyle="--", label="Military 40 dB")
    axes[0].set_ylabel("SE$_{Total}$ (dB)", fontsize=STYLE["fontsize"])
    axes[0].set_title("Total SE by Stack Configuration", fontsize=STYLE["titlesize"])
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=STYLE["grid_alpha"])
    axes[0].set_ylim(0, max(se_totals) * 1.2)

    # Right: per-layer SE (single-layer equivalent) stacked bar
    layer_colours = ["#4472c4", "#ed7d31", "#a9d18e", "#ffc000"]
    bottom_dict = {s: 0.0 for s in stack_names}
    layer_count = max(len(stack_results[s]["layers"]) for s in stack_names)

    for l_idx in range(layer_count):
        layer_ses  = []
        layer_name = ""
        for s in stack_names:
            lyrs = stack_results[s]["layers"]
            if l_idx < len(lyrs):
                layer_ses.append(lyrs[l_idx]["SE_single_layer"])
                layer_name = lyrs[l_idx]["name"]
            else:
                layer_ses.append(0.0)

        axes[1].bar(stack_names, layer_ses,
                    bottom=[bottom_dict[s] for s in stack_names],
                    color=layer_colours[l_idx % len(layer_colours)],
                    edgecolor="white", linewidth=0.8,
                    label=layer_name, width=0.45)

        for i, s in enumerate(stack_names):
            bottom_dict[s] += layer_ses[i]

    axes[1].set_ylabel("SE Contribution (dB)", fontsize=STYLE["fontsize"])
    axes[1].set_title("Per-Layer SE Contribution", fontsize=STYLE["titlesize"])
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(axis="y", alpha=STYLE["grid_alpha"])

    fig.tight_layout()
    _save(fig, filename)
    return fig


# ---------------------------------------------------------------------------
# 6. Predicted vs Actual SE (ML)
# ---------------------------------------------------------------------------

def plot_predicted_vs_actual(y_test, y_pred, r2, rmse,
                              filename="ml_predicted_vs_actual.png"):
    """
    Scatter plot of ML-predicted SE against physics-computed SE.

    Perfect predictions fall on the diagonal. Spread around the diagonal
    represents model error. R² and RMSE are annotated on the plot.

    Parameters
    ----------
    y_test : ndarray
        True SE values [dB].
    y_pred : ndarray
        Predicted SE values [dB].
    r2 : float
        R² coefficient of determination.
    rmse : float
        Root mean squared error [dB].
    filename : str
        Output filename.

    Returns
    -------
    matplotlib.figure.Figure

    References
    ----------
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    """
    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(y_test, y_pred, alpha=0.55, s=25,
               color="#1f77b4", edgecolors="none", label="Test samples")

    # Perfect-prediction diagonal
    lims = [0, max(y_test.max(), y_pred.max()) * 1.05]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")

    ax.set_xlabel("True SE (dB)",      fontsize=STYLE["fontsize"])
    ax.set_ylabel("Predicted SE (dB)", fontsize=STYLE["fontsize"])
    ax.set_title("ML Ensemble: Predicted vs Actual SE",
                 fontsize=STYLE["titlesize"])

    ax.text(0.05, 0.92, f"R² = {r2:.4f}\nRMSE = {rmse:.4f} dB",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    ax.legend(fontsize=9)
    ax.grid(True, alpha=STYLE["grid_alpha"])
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    _save(fig, filename)
    return fig


# ---------------------------------------------------------------------------
# 7. Feature Importance Bar Chart
# ---------------------------------------------------------------------------

def plot_feature_importance(importances_dict, feature_names,
                             filename="feature_importance.png"):
    """
    Horizontal bar chart of feature importances from RF and GB models.

    Feature importance (from tree-based models) tells us WHICH input features
    most strongly predict the SE. Conductivity and thickness are expected to
    dominate; this plot confirms (or challenges) that expectation.

    Parameters
    ----------
    importances_dict : dict
        {"RandomForest": ndarray, "GradientBoosting": ndarray}
    feature_names : list of str
        Feature labels in the same order as the importance arrays.
    filename : str
        Output filename.

    Returns
    -------
    matplotlib.figure.Figure

    References
    ----------
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colours = {"RandomForest": "#1f77b4", "GradientBoosting": "#ff7f0e"}

    for ax, (model_name, imp) in zip(axes, importances_dict.items()):
        # Sort features by importance
        idx = np.argsort(imp)
        sorted_names = [feature_names[i] for i in idx]
        sorted_imp   = imp[idx]

        ax.barh(sorted_names, sorted_imp,
                color=colours[model_name], edgecolor="white")
        ax.set_xlabel("Feature Importance", fontsize=STYLE["fontsize"])
        ax.set_title(f"{model_name}\nFeature Importances",
                     fontsize=STYLE["titlesize"])
        ax.grid(axis="x", alpha=STYLE["grid_alpha"])

    fig.tight_layout()
    _save(fig, filename)
    return fig


# ---------------------------------------------------------------------------
# 8. Pareto Front
# ---------------------------------------------------------------------------

def plot_pareto_front(se_array, rho_array, civ_result=None, mil_result=None,
                      filename="pareto_front.png"):
    """
    Scatter plot of the Pareto front: SE vs areal density.

    Points on the Pareto front represent optimal designs where you cannot
    improve SE without increasing weight (and vice versa). This is the core
    trade-off visualisation for shield design.

    Parameters
    ----------
    se_array : ndarray
        SE values on the Pareto front [dB].
    rho_array : ndarray
        Areal density values [kg/m²].
    civ_result : dict, optional
        Civilian optimisation result (plotted as a special marker).
    mil_result : dict, optional
        Military optimisation result (plotted as a special marker).
    filename : str
        Output filename.

    Returns
    -------
    matplotlib.figure.Figure

    References
    ----------
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    """
    fig, ax = plt.subplots(figsize=STYLE["figsize"])

    ax.scatter(se_array, rho_array, color="#1f77b4", s=40, alpha=0.7,
               zorder=3, label="Pareto-optimal designs")
    ax.plot(se_array, rho_array, color="#1f77b4", linewidth=1.2,
            alpha=0.5, zorder=2)

    # Mark reference targets
    ax.axvline(20, color="steelblue", linestyle="--", linewidth=1.2,
               label="Civilian target (20 dB)")
    ax.axvline(40, color="firebrick", linestyle="--", linewidth=1.2,
               label="Military target (40 dB)")

    # Mark optimiser solutions
    if civ_result:
        ax.scatter(civ_result["SE_achieved_dB"],
                   civ_result["areal_density_kg_m2"],
                   color="steelblue", s=120, marker="*", zorder=5,
                   label="Civilian opt. solution")
    if mil_result:
        ax.scatter(mil_result["SE_achieved_dB"],
                   mil_result["areal_density_kg_m2"],
                   color="firebrick", s=120, marker="*", zorder=5,
                   label="Military opt. solution")

    ax.set_xlabel("SE$_{Total}$ (dB)",       fontsize=STYLE["fontsize"])
    ax.set_ylabel("Areal Density (kg/m²)",   fontsize=STYLE["fontsize"])
    ax.set_title("Pareto Front: Shielding Effectiveness vs Weight",
                 fontsize=STYLE["titlesize"])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=STYLE["grid_alpha"])

    _save(fig, filename)
    return fig
