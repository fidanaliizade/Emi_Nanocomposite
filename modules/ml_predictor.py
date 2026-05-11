"""
ml_predictor.py — Machine-Learning Ensemble SE Predictor

--- MOTIVATION ---

Physics models (Schelkunoff, TMM) are accurate for simple geometries, but
real composites have complex morphologies: foam networks, gradient structures,
porosity, multi-scale filler distributions. Machine learning can learn
structure-property relationships directly from data.

--- APPROACH ---

1. Generate a synthetic dataset of 500 samples.
   • Features are sampled from realistic ranges.
   • SE is computed from physics (Module 1) + controlled noise.
   • Porosity and multi-layer effects are included as modifiers.

2. Train three ML models:
   • RandomForestRegressor   — captures non-linear thresholds (percolation!)
   • GradientBoostingRegressor — sequential corrective learning, high accuracy
   • SVR (Support Vector Regression) — robust to outliers, good generalisation

3. Build a weighted ensemble.
   • Weights are proportional to each model's cross-validation R² score.
   • Final prediction = weighted average of the three model outputs.

References:
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285 — ML ensemble EMI prediction
    [4] ACS Omega (2022) — Polymer nanocomposite EMI shielding review
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import r2_score, mean_squared_error

from modules.shielding_theory import SE_total as physics_SE
from config import PERCOLATION_PARAMS


# ---------------------------------------------------------------------------
# Filler lookup table (maps integer encoding to physical parameters)
# ---------------------------------------------------------------------------
FILLER_LOOKUP = {
    0: {"name": "CNT",          "mu_r": 1.0,  "phi_c": 0.003, "t_exp": 2.0, "sigma_0": 1e6},
    1: {"name": "Graphene",     "mu_r": 1.0,  "phi_c": 0.005, "t_exp": 1.8, "sigma_0": 1e6},
    2: {"name": "MXene",        "mu_r": 1.2,  "phi_c": 0.008, "t_exp": 2.1, "sigma_0": 8e5},
    3: {"name": "Carbon_Black", "mu_r": 1.0,  "phi_c": 0.050, "t_exp": 2.0, "sigma_0": 1e4},
    4: {"name": "Fe3O4",        "mu_r": 5.0,  "phi_c": 0.120, "t_exp": 1.5, "sigma_0": 25.0},
    5: {"name": "RGO_MWCNT",    "mu_r": 1.1,  "phi_c": 0.003, "t_exp": 1.9, "sigma_0": 1e6},
}

FEATURE_NAMES = [
    "filler_type",          # integer 0–5 (encoded)
    "filler_loading_wt%",   # weight percent of filler
    "thickness_mm",         # shield thickness in mm
    "porosity_%",           # void/pore content (reduces solid volume)
    "num_layers",           # number of laminated layers
    "frequency_GHz",        # operating frequency
    "conductivity_S_m",     # effective composite conductivity (computed)
]


# ---------------------------------------------------------------------------
# Synthetic Dataset Generation
# ---------------------------------------------------------------------------

def _compute_conductivity(filler_code, loading_wt):
    """
    Compute effective conductivity via percolation power law.

    Parameters
    ----------
    filler_code : int
        Integer filler type code (0–5).
    loading_wt : float
        Filler loading [wt%].

    Returns
    -------
    float
        Effective conductivity [S/m].
    """
    p     = FILLER_LOOKUP[filler_code]
    phi   = loading_wt / 100.0   # approx vol fraction (assumes similar densities)
    phi_c = p["phi_c"]
    t     = p["t_exp"]
    s0    = p["sigma_0"]
    if phi > phi_c:
        return s0 * (phi - phi_c) ** t
    return 1e-10   # below percolation → effectively insulating


def generate_dataset(n_samples=500, seed=42):
    """
    Generate a synthetic SE dataset using physics + realistic variability.

    HOW EACH FEATURE AFFECTS SE:
    - Higher filler_loading → higher conductivity → higher SE_A and SE_R
    - Greater thickness → more skin depths → higher SE_A
    - Higher porosity → reduces effective solid volume → lower SE
    - More layers → additional shielding interfaces → higher SE
    - Higher frequency → smaller skin depth → higher SE_A but lower SE_R
    - Higher conductivity → higher SE (dominant effect)

    Physics noise (±10 %) simulates real-world morphological variability
    (non-uniform dispersion, filler alignment, etc.).

    Parameters
    ----------
    n_samples : int
        Number of samples to generate. Default: 500.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple
        (X, y, df) where X is the feature matrix [n_samples, 7],
        y is the target SE array [n_samples], and df is a pandas DataFrame.

    References
    ----------
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    """
    rng = np.random.default_rng(seed)

    # Sample features uniformly from realistic physical ranges
    filler_type  = rng.integers(0, 6, size=n_samples)           # 0–5
    loading_wt   = rng.uniform(1.0,  30.0,  size=n_samples)    # wt%
    thickness_mm = rng.uniform(0.5,  10.0,  size=n_samples)    # mm
    porosity_pct = rng.uniform(0.0,  60.0,  size=n_samples)    # %
    num_layers   = rng.integers(1, 6,        size=n_samples)    # 1–5
    freq_GHz     = rng.uniform(8.0,  40.0,  size=n_samples)    # GHz

    # Derived: effective conductivity from percolation
    conductivity = np.array([
        _compute_conductivity(fc, lw)
        for fc, lw in zip(filler_type, loading_wt)
    ])

    # Physics-based SE calculation
    se_values = np.zeros(n_samples)
    for i in range(n_samples):
        ft   = int(filler_type[i])
        mu_r = FILLER_LOOKUP[ft]["mu_r"]
        freq = freq_GHz[i] * 1e9

        # Effective thickness: porosity reduces the solid fraction
        # (pores are transparent to EM waves — they don't contribute to SE)
        t_eff = thickness_mm[i] * 1e-3 * (1.0 - porosity_pct[i] / 100.0)
        t_eff = max(t_eff, 1e-6)  # prevent zero thickness

        sigma = conductivity[i]
        if sigma < 1e-6:
            # Below percolation: very low SE (mostly dielectric reflection)
            se = 2.0 + rng.uniform(0, 2)
        else:
            # Physics SE from Schelkunoff model
            se_phys = physics_SE(sigma, mu_r, freq, t_eff)

            # Multiple layers provide additional shielding (diminishing returns)
            layer_factor = 1.0 + 0.25 * (num_layers[i] - 1)
            se = float(se_phys) * layer_factor

        # Cap at 100 dB (practical upper limit), add ±10% noise
        se = np.clip(se, 0.0, 100.0)
        noise = rng.normal(0.0, 0.05 * se + 0.5)
        se = np.clip(se + noise, 0.0, 100.0)
        se_values[i] = se

    # Assemble feature matrix
    X = np.column_stack([
        filler_type, loading_wt, thickness_mm,
        porosity_pct, num_layers, freq_GHz, conductivity
    ])
    y = se_values

    # Also return as a DataFrame for saving / inspection
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["SE_total_dB"] = y

    return X, y, df


# ---------------------------------------------------------------------------
# Ensemble Model Class
# ---------------------------------------------------------------------------

class EnsembleSEPredictor:
    """
    Weighted ensemble of RandomForest, GradientBoosting, and SVR models.

    The ensemble weight of each model is proportional to its 5-fold
    cross-validation R² score on the training set. This automatically
    down-weights poor models and up-weights accurate ones.

    References
    ----------
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    """

    def __init__(self):
        """Initialise base models (not yet trained)."""
        self.rf   = RandomForestRegressor(n_estimators=150, max_depth=12,
                                          random_state=42, n_jobs=-1)
        self.gb   = GradientBoostingRegressor(n_estimators=150, learning_rate=0.08,
                                              max_depth=5, random_state=42)
        self.svr  = SVR(kernel="rbf", C=10.0, epsilon=0.5)

        self.scaler  = StandardScaler()
        self.weights = None           # set during fit()
        self.is_fitted = False

        # Results stored after training
        self.metrics = {}
        self.importances = {}

    def fit(self, X, y):
        """
        Train all three base models and compute ensemble weights.

        Weights are derived from 5-fold cross-validation R² so the ensemble
        automatically favours the best-performing model.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Feature matrix.
        y : ndarray, shape (n_samples,)
            Target SE values [dB].
        """
        # Scale features: SVR is sensitive to feature scale; RF/GB less so,
        # but scaling does no harm and keeps the code uniform.
        X_scaled = self.scaler.fit_transform(X)

        # 5-fold CV R² for each model
        cv_rf  = cross_val_score(self.rf,  X_scaled, y, cv=5, scoring="r2").mean()
        cv_gb  = cross_val_score(self.gb,  X_scaled, y, cv=5, scoring="r2").mean()
        cv_svr = cross_val_score(self.svr, X_scaled, y, cv=5, scoring="r2").mean()

        # Clip negative R² to 0 before normalising (negative = model worse than mean)
        r2_scores = np.array([max(cv_rf, 0), max(cv_gb, 0), max(cv_svr, 0)])
        total = r2_scores.sum()
        self.weights = r2_scores / total if total > 0 else np.array([1/3, 1/3, 1/3])

        # Train each model on the full training set
        self.rf.fit(X_scaled, y)
        self.gb.fit(X_scaled, y)
        self.svr.fit(X_scaled, y)
        self.is_fitted = True

        # Store CV scores in metrics
        self.metrics["cv_R2"] = {
            "RandomForest":       round(cv_rf, 4),
            "GradientBoosting":   round(cv_gb, 4),
            "SVR":                round(cv_svr, 4),
        }
        self.metrics["weights"] = {
            "RandomForest":       round(self.weights[0], 4),
            "GradientBoosting":   round(self.weights[1], 4),
            "SVR":                round(self.weights[2], 4),
        }

        # Feature importances (RF and GB provide these; SVR does not)
        self.importances["RandomForest"]     = self.rf.feature_importances_
        self.importances["GradientBoosting"] = self.gb.feature_importances_

    def predict(self, X):
        """
        Generate ensemble predictions.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Feature matrix.

        Returns
        -------
        ndarray, shape (n_samples,)
            Predicted SE [dB].
        """
        assert self.is_fitted, "Call fit() before predict()."
        X_scaled = self.scaler.transform(X)
        pred_rf  = self.rf.predict(X_scaled)
        pred_gb  = self.gb.predict(X_scaled)
        pred_svr = self.svr.predict(X_scaled)
        w = self.weights
        return w[0] * pred_rf + w[1] * pred_gb + w[2] * pred_svr

    def evaluate(self, X_test, y_test):
        """
        Compute R² and RMSE on a held-out test set.

        Parameters
        ----------
        X_test : ndarray
            Test feature matrix.
        y_test : ndarray
            True SE values.

        Returns
        -------
        dict
            {"R2": float, "RMSE": float}
        """
        y_pred = self.predict(X_test)
        r2   = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        return {"R2": round(r2, 4), "RMSE": round(rmse, 4), "y_pred": y_pred}


# ---------------------------------------------------------------------------
# Top-level runner
# ---------------------------------------------------------------------------

def run_ml_pipeline(n_samples=500, seed=42, data_dir="data"):
    """
    Full ML pipeline: generate data → split → train → evaluate.

    Saves the synthetic dataset to data/literature_dataset.csv.

    Parameters
    ----------
    n_samples : int
        Number of synthetic samples.
    seed : int
        Random seed.
    data_dir : str
        Directory to save the CSV file.

    Returns
    -------
    dict
        Pipeline results including model, metrics, predictions.

    References
    ----------
    [1] Shi et al. (2025), Chem. Eng. Journal 521, 166285
    """
    print("  Generating synthetic dataset ...")
    X, y, df = generate_dataset(n_samples=n_samples, seed=seed)

    # Save to CSV for inspection / reproducibility
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "literature_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Dataset saved to {csv_path}  ({len(df)} samples)")

    # Train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed)

    print("  Training ensemble (RF + GB + SVR) ...")
    model = EnsembleSEPredictor()
    model.fit(X_train, y_train)

    # Evaluate
    eval_results = model.evaluate(X_test, y_test)

    print(f"  Ensemble R²   = {eval_results['R2']:.4f}")
    print(f"  Ensemble RMSE = {eval_results['RMSE']:.4f} dB")
    print(f"  Model weights : RF={model.weights[0]:.3f}  "
          f"GB={model.weights[1]:.3f}  SVR={model.weights[2]:.3f}")

    return {
        "model":       model,
        "X_test":      X_test,
        "y_test":      y_test,
        "y_pred":      eval_results["y_pred"],
        "R2":          eval_results["R2"],
        "RMSE":        eval_results["RMSE"],
        "cv_R2":       model.metrics["cv_R2"],
        "weights":     model.metrics["weights"],
        "importances": model.importances,
        "feature_names": FEATURE_NAMES,
    }
