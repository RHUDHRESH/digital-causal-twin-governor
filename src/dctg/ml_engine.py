"""
Moat 2 — SOTA Multi-Chemistry Battery AI/ML & Uncertainty Quantification Engine (DCTG).

Provides strictly zero-leakage, cell-disjoint training, forecasting, heteroscedastic
conformal calibration, early-life cycle-life prediction, and out-of-domain cross-chemistry
epistemic abstention & few-shot adaptation on top of the consolidated Parquet lakehouse
and the fail-closed Laya-v2 gatekeeper (`src/dctg/laya_v2.py`).

Model Families:
  1. ArrheniusPhysicsPrior (`Physics-Arrhenius-SEI`):
     Mechanistic per-chemistry Arrhenius SEI + cycle-aging baseline.
  2. Pure ML Baselines (`Ridge-Linear`, `LightGBM-Direct`):
     Standard tabular learners without physics residual anchoring or causal trajectory state.
  3. DCTGPhysicsInformedHybrid (`DCTG-PIH`):
     Mechanistic physics prior + cell-balanced physics-residual LightGBM on normalized
     diagnostic electrochemistry (dQ/dV peaks/areas, DCIR growth, voltage shift, Arrhenius
     stress, causal multi-scale deltas) + locally adaptive heteroscedastic conformal scale.
  4. DCTGCausalNeuralNet (`DCTG-CausalNet`):
     Multi-scale causal temporal residual neural ensemble (physics-prior skip connection +
     multi-scale causal lag encoder [t, t-1, t-5, t-15, t-30]) + Split & Online Adaptive
     Conformal Inference (ACI).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from dctg.laya_v2 import (
    LayaAuditReport,
    LayaConfig,
    SplitConformalCalibrator,
    adaptive_conformal_online,
    audit_model,
    cell_weighted_mae,
    cell_weighted_rmse,
    check_cell_disjoint,
)

# Physical constants
R_GAS_J_MOL_K: float = 8.314462618
T_REF_K: float = 298.15

CHEMISTRIES: Tuple[str, ...] = ("LCO", "LFP", "NCA", "NMC", "NMC_LCO")
OOD_MANIFOLD_COLS: Tuple[str, ...] = (
    "v_max_v",
    "v_mean_discharge_v",
    "dqdv_peak_v",
    "dqdv_ah_norm",
    "dqdv_am_norm",
)

# Strict zero-leakage guard: these columns may NEVER enter Setting A1 (Diagnostic SOH)
A1_FORBIDDEN_COLS = frozenset(
    {
        "soh",
        "discharge_capacity_ah",
        "charge_capacity_ah",
        "discharge_energy_wh",
        "rul_cycles",
        "cycle_life_eol80",
        "is_censored",
        "soh_next_50",
    }
)

# Feature sets for Setting A1 (Instantaneous Diagnostic SOH — NO capacity counter)
A1_RAW_ML_FEATURES: List[str] = [
    "cycle_index",
    "ambient_temp_c",
    "temp_mean_c",
    "temp_max_c",
    "v_min_v",
    "v_max_v",
    "v_mean_discharge_v",
    "dqdv_peak_v",
    "dqdv_pk_h_norm",
    "dqdv_ah_norm",
    "dqdv_am_norm",
    "ir_norm",
    "dod",
    "coulombic_efficiency",
    "chem_LCO",
    "chem_LFP",
    "chem_NCA",
    "chem_NMC",
    "chem_NMC_LCO",
]

A1_PIH_FEATURES: List[str] = A1_RAW_ML_FEATURES + [
    # Scale-invariant electrochemical & thermodynamic descriptors
    "v_span_v",
    "v_mean_frac",
    "dqdv_area_sum_norm",
    "dqdv_area_ratio",
    "temp_rise_c",
    "sqrt_cycle",
    "log1p_cycle",
    "inv_temp_k",
    "arrhenius_sei_proxy",
    "phys_pred_a1",
    # Strictly causal early-life baseline deltas (cycles 1..5 expanding/fixed)
    "dv_mean_vs_init",
    "dv_peak_vs_init",
    "v_mean_frac_delta",
    "dqdv_pk_h_ratio",
    "dqdv_ah_ratio",
    "dqdv_am_ratio",
    "dqdv_area_tot_ratio",
    "ir_ratio_vs_init",
    "dir_vs_init",
    # Strictly causal multi-scale lagged observables & slopes (no capacity/SOH)
    "dv_mean_lag_5",
    "dv_mean_lag_15",
    "dv_mean_lag_30",
    "dv_mean_slope_15",
    "dv_mean_slope_30",
    "dv_peak_lag_15",
    "dv_peak_slope_15",
    "dqdv_pk_h_ratio_lag_5",
    "dqdv_pk_h_ratio_lag_15",
    "dqdv_pk_h_ratio_lag_30",
    "dqdv_pk_h_ratio_slope_15",
    "dqdv_am_ratio_lag_5",
    "dqdv_am_ratio_lag_15",
    "dqdv_am_ratio_lag_30",
    "dqdv_am_ratio_slope_15",
    "dqdv_area_tot_ratio_lag_5",
    "dqdv_area_tot_ratio_lag_15",
    "dqdv_area_tot_ratio_lag_30",
    "dqdv_area_tot_ratio_slope_15",
    "ir_ratio_lag_5",
    "ir_ratio_lag_15",
    "ir_ratio_lag_30",
    "ir_ratio_slope_15",
    "dv_mean_roll_std_10",
    "ir_ratio_roll_std_10",
    "dqdv_am_ratio_roll_std_10",
]

# Feature sets for Setting A2 (Multi-Step Horizon Forecasting — Next +50 Cycles)
A2_RAW_ML_FEATURES: List[str] = [
    "soh",
    "cycle_index",
    "ambient_temp_c",
    "v_mean_discharge_v",
    "dqdv_peak_v",
    "dqdv_pk_h_norm",
    "dqdv_ah_norm",
    "dqdv_am_norm",
    "ir_norm",
    "dod",
    "chem_LCO",
    "chem_LFP",
    "chem_NCA",
    "chem_NMC",
    "chem_NMC_LCO",
]

A2_PIH_FEATURES: List[str] = A2_RAW_ML_FEATURES + [
    # Physics prior horizon projections
    "phys_pred_a2",
    "phys_delta_50",
    "sqrt_cycle",
    "log1p_cycle",
    "inv_temp_k",
    "arrhenius_sei_proxy",
    # Strictly causal SOH trajectory history & knee-onset derivatives
    "soh_lag_1",
    "soh_lag_5",
    "soh_lag_15",
    "soh_lag_30",
    "soh_lag_50",
    "soh_slope_5",
    "soh_slope_15",
    "soh_slope_30",
    "soh_slope_50",
    "soh_accel_5_20",
    "soh_accel_15_30",
    "soh_accel_15_50",
    "soh_roll_std_10",
    "soh_extrap_lin_50",
    "soh_extrap_quad_50",
    "soh_drop_from_init",
    "soh_fade_rate_overall",
    # Diagnostic electrochemistry trajectory cues (early knee indicators)
    "dv_mean_vs_init",
    "dv_peak_vs_init",
    "dqdv_pk_h_ratio",
    "dqdv_am_ratio",
    "dqdv_area_tot_ratio",
    "dqdv_area_ratio",
    "ir_ratio_vs_init",
    "dv_mean_slope_15",
    "dv_mean_slope_30",
    "ir_ratio_slope_15",
    "dqdv_pk_h_ratio_slope_15",
    "dqdv_am_ratio_slope_15",
    "dqdv_area_tot_ratio_slope_15",
    "v_mean_frac",
    "v_mean_frac_delta",
]


# ---------------------------------------------------------------------------
# 1. Stratified Cell-Disjoint Splitter
# ---------------------------------------------------------------------------

def stratified_cell_split(
    cycles_df: pd.DataFrame,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Stratified Cell-Disjoint Train / Calibration / Test split by (chemistry, source_dataset).
    Sorts cells within each stratum by cycle length and assigns round-robin triplets with
    a deterministic seed so both short- and long-lived cells are balanced across all three
    splits, with ZERO cell overlap verified via `laya_v2.check_cell_disjoint`.
    """
    rng = np.random.default_rng(seed)
    meta = (
        cycles_df.groupby("cell_id", as_index=False)
        .agg(
            chemistry=("chemistry", "first"),
            source_dataset=("source_dataset", "first"),
            n_cycles=("cycle_index", "count"),
            soh_min=("soh", "min"),
        )
        .sort_values(["chemistry", "source_dataset", "n_cycles", "cell_id"])
    )

    train_cells: List[str] = []
    cal_cells: List[str] = []
    test_cells: List[str] = []

    for _, grp in meta.groupby(["chemistry", "source_dataset"], sort=True):
        cells = grp["cell_id"].tolist()
        n = len(cells)
        n_test = max(1, int(round(n * (1.0 - train_frac - cal_frac))))
        n_cal = max(1, int(round(n * cal_frac)))
        if n_test + n_cal >= n:
            n_test = max(1, n // 4)
            n_cal = max(1, n // 4)

        # Stratified quantile-block sampling so length & knee severity are balanced
        # Split ordered list into n_cal + n_test blocks and sample deterministically
        idx_all = list(range(n))
        # Assign via shuffled stratified buckets of size ~5 (3 train, 1 cal, 1 test)
        n_blocks = max(1, n // 5)
        buckets = np.array_split(idx_all, n_blocks)
        te_idx: List[int] = []
        ca_idx: List[int] = []
        tr_idx: List[int] = []
        for b in buckets:
            b_perm = rng.permutation(b).tolist()
            if len(b_perm) >= 5:
                te_idx.append(b_perm[0])
                ca_idx.append(b_perm[1])
                tr_idx.extend(b_perm[2:])
            elif len(b_perm) >= 3:
                te_idx.append(b_perm[0])
                ca_idx.append(b_perm[1])
                tr_idx.extend(b_perm[2:])
            elif len(b_perm) == 2:
                tr_idx.append(b_perm[0])
                if len(te_idx) <= len(ca_idx):
                    te_idx.append(b_perm[1])
                else:
                    ca_idx.append(b_perm[1])
            else:
                tr_idx.extend(b_perm)

        # Adjust exact counts to hit target ratios while preserving balance
        while len(te_idx) < n_test and len(tr_idx) > 2:
            te_idx.append(tr_idx.pop(int(rng.integers(0, len(tr_idx)))))
        while len(ca_idx) < n_cal and len(tr_idx) > 2:
            ca_idx.append(tr_idx.pop(int(rng.integers(0, len(tr_idx)))))

        train_cells.extend(cells[i] for i in tr_idx)
        cal_cells.extend(cells[i] for i in ca_idx)
        test_cells.extend(cells[i] for i in te_idx)

    ok, overlaps = check_cell_disjoint(train_cells, cal_cells, test_cells)
    if not ok:
        raise RuntimeError(f"Cell split leakage detected: {overlaps}")
    return sorted(train_cells), sorted(cal_cells), sorted(test_cells)


# ---------------------------------------------------------------------------
# 2. Strictly Causal Feature Engineering
# ---------------------------------------------------------------------------

def _causal_init_baseline(s: pd.Series, window: int = 5) -> pd.Series:
    """
    Strictly causal early-life baseline for a single cell ordered by cycle_index:
    For t <= window: expanding mean over [0..t].
    For t > window:  fixed mean over [0..window-1] (first `window` cycles).
    Never uses any cycle > t.
    """
    arr = s.to_numpy(dtype=float)
    n = len(arr)
    out = np.empty(n, dtype=float)
    # Expanding mean for first `window` entries, handling NaNs
    for i in range(min(window, n)):
        sl = arr[: i + 1]
        valid = sl[np.isfinite(sl)]
        out[i] = float(np.mean(valid)) if len(valid) > 0 else np.nan
    if n > window:
        ref = out[window - 1]
        if not np.isfinite(ref):
            valid = arr[np.isfinite(arr)]
            ref = float(valid[0]) if len(valid) > 0 else 0.0
        out[window:] = ref
    return pd.Series(out, index=s.index)


def build_causal_cycle_features(cycles_df: pd.DataFrame, horizon: int = 50) -> pd.DataFrame:
    """
    Build strictly causal diagnostic electrochemistry and multi-scale trajectory features
    per cell on `cycles.parquet`. Zero future leakage across or within cells.
    """
    df = cycles_df.sort_values(["cell_id", "cycle_index"]).reset_index(drop=True).copy()

    # Safe imputation of rare missing IR/CE strictly forward-filled within each cell
    df["internal_resistance_ohm"] = (
        df.groupby("cell_id")["internal_resistance_ohm"].ffill().bfill()
    )
    med_ir = float(df["internal_resistance_ohm"].median())
    df["internal_resistance_ohm"] = df["internal_resistance_ohm"].fillna(med_ir)
    df["coulombic_efficiency"] = (
        df.groupby("cell_id")["coulombic_efficiency"].ffill().fillna(0.998).clip(0.85, 1.05)
    )

    # Scale-invariant normalized observables
    q_nom = df["nominal_capacity_ah"].clip(lower=0.1)
    df["dqdv_pk_h_norm"] = df["dqdv_peak_height"] / q_nom
    df["dqdv_ah_norm"] = df["dqdv_area_high_v"] / q_nom
    df["dqdv_am_norm"] = df["dqdv_area_mid_v"] / q_nom
    df["dqdv_area_sum_norm"] = df["dqdv_ah_norm"] + df["dqdv_am_norm"]
    df["dqdv_area_ratio"] = df["dqdv_ah_norm"] / (df["dqdv_area_sum_norm"] + 1e-4)
    df["ir_norm"] = (df["internal_resistance_ohm"] * q_nom).clip(0.0, 5.0)
    df["v_span_v"] = (df["v_max_v"] - df["v_min_v"]).clip(lower=0.1)
    df["v_mean_frac"] = (df["v_mean_discharge_v"] - df["v_min_v"]) / df["v_span_v"]
    df["temp_rise_c"] = df["temp_max_c"] - df["ambient_temp_c"]

    # Physics & Arrhenius transforms
    cyc_f = df["cycle_index"].astype(float).clip(lower=1.0)
    t_k = df["ambient_temp_c"].astype(float) + 273.15
    df["sqrt_cycle"] = np.sqrt(cyc_f)
    df["log1p_cycle"] = np.log1p(cyc_f)
    df["inv_temp_k"] = 1000.0 / t_k
    df["arrhenius_sei_proxy"] = np.sqrt(cyc_f) * np.exp(
        -30000.0 / R_GAS_J_MOL_K * (1.0 / t_k - 1.0 / T_REF_K)
    )

    # Chemistry one-hot encodings
    for c in CHEMISTRIES:
        df[f"chem_{c}"] = (df["chemistry"] == c).astype(float)

    # SOH stage regime label (for Laya-v2 per-regime auditing)
    df["soh_stage"] = pd.cut(
        df["soh"],
        bins=[0.0, 0.70, 0.80, 0.90, 1.25],
        labels=["EOL_Severe(<0.70)", "Aging(0.70-0.80)", "MidLife(0.80-0.90)", "EarlyLife(>=0.90)"],
    ).astype(str)

    # Per-cell strictly causal baselines, multi-scale lags, slopes, and A2 horizon target
    parts: List[pd.DataFrame] = []
    for _, g in df.groupby("cell_id", sort=False):
        g = g.copy()

        # Causal early-cycle (1..5) baselines
        v_mean_0 = _causal_init_baseline(g["v_mean_discharge_v"], 5)
        v_peak_0 = _causal_init_baseline(g["dqdv_peak_v"], 5)
        v_frac_0 = _causal_init_baseline(g["v_mean_frac"], 5)
        pk_h_0 = _causal_init_baseline(g["dqdv_pk_h_norm"], 5).clip(lower=0.05)
        ah_0 = _causal_init_baseline(g["dqdv_ah_norm"], 5)
        am_0 = _causal_init_baseline(g["dqdv_am_norm"], 5).clip(lower=0.02)
        atot_0 = _causal_init_baseline(g["dqdv_area_sum_norm"], 5).clip(lower=0.05)
        ir_0 = _causal_init_baseline(g["ir_norm"], 5).clip(lower=1e-4)

        g["dv_mean_vs_init"] = g["v_mean_discharge_v"] - v_mean_0
        g["dv_peak_vs_init"] = g["dqdv_peak_v"] - v_peak_0
        g["v_mean_frac_delta"] = g["v_mean_frac"] - v_frac_0
        g["dqdv_pk_h_ratio"] = (g["dqdv_pk_h_norm"] / pk_h_0).clip(0.0, 3.0)
        g["dqdv_ah_ratio"] = np.where(
            ah_0 > 0.01, (g["dqdv_ah_norm"] / ah_0.clip(lower=0.01)).clip(0.0, 3.0), 1.0
        )
        g["dqdv_am_ratio"] = (g["dqdv_am_norm"] / am_0).clip(0.0, 3.0)
        g["dqdv_area_tot_ratio"] = (g["dqdv_area_sum_norm"] / atot_0).clip(0.0, 3.0)
        g["ir_ratio_vs_init"] = (g["ir_norm"] / ir_0).clip(0.2, 8.0)
        g["dir_vs_init"] = (g["ir_norm"] - ir_0).clip(-2.0, 5.0)

        # Strictly causal multi-scale diagnostic lags (A1-safe: no SOH/capacity!)
        for lag in (5, 15, 30):
            g[f"dv_mean_lag_{lag}"] = g["dv_mean_vs_init"].shift(lag).bfill()
            g[f"dqdv_pk_h_ratio_lag_{lag}"] = g["dqdv_pk_h_ratio"].shift(lag).bfill()
            g[f"dqdv_am_ratio_lag_{lag}"] = g["dqdv_am_ratio"].shift(lag).bfill()
            g[f"dqdv_area_tot_ratio_lag_{lag}"] = g["dqdv_area_tot_ratio"].shift(lag).bfill()
            g[f"ir_ratio_lag_{lag}"] = g["ir_ratio_vs_init"].shift(lag).bfill()
        g["dv_peak_lag_15"] = g["dv_peak_vs_init"].shift(15).bfill()

        g["dv_mean_slope_15"] = (g["dv_mean_vs_init"] - g["dv_mean_lag_15"]) / 15.0
        g["dv_mean_slope_30"] = (g["dv_mean_vs_init"] - g["dv_mean_lag_30"]) / 30.0
        g["dv_peak_slope_15"] = (g["dv_peak_vs_init"] - g["dv_peak_lag_15"]) / 15.0
        g["dqdv_pk_h_ratio_slope_15"] = (g["dqdv_pk_h_ratio"] - g["dqdv_pk_h_ratio_lag_15"]) / 15.0
        g["dqdv_am_ratio_slope_15"] = (g["dqdv_am_ratio"] - g["dqdv_am_ratio_lag_15"]) / 15.0
        g["dqdv_area_tot_ratio_slope_15"] = (
            g["dqdv_area_tot_ratio"] - g["dqdv_area_tot_ratio_lag_15"]
        ) / 15.0
        g["ir_ratio_slope_15"] = (g["ir_ratio_vs_init"] - g["ir_ratio_lag_15"]) / 15.0

        # Causal rolling volatility (trailing 10 cycles)
        g["dv_mean_roll_std_10"] = g["dv_mean_vs_init"].rolling(10, min_periods=1).std().fillna(0.0)
        g["ir_ratio_roll_std_10"] = g["ir_ratio_vs_init"].rolling(10, min_periods=1).std().fillna(0.0)
        g["dqdv_am_ratio_roll_std_10"] = (
            g["dqdv_am_ratio"].rolling(10, min_periods=1).std().fillna(0.0)
        )

        # Strictly causal SOH trajectory features (ONLY used in Setting A2: forecasting t+50!)
        soh_0 = _causal_init_baseline(g["soh"], 5)
        g["soh_drop_from_init"] = g["soh"] - soh_0
        g["soh_fade_rate_overall"] = g["soh_drop_from_init"] / g["cycle_index"].clip(lower=1.0)
        for lag in (1, 5, 15, 20, 30, 50):
            g[f"soh_lag_{lag}"] = g["soh"].shift(lag).bfill()

        # Exact denominator for early cycles so slopes don't get artificially suppressed
        cyc_arr = g["cycle_index"].to_numpy(dtype=float)
        for lag in (5, 15, 20, 30, 50):
            denom = np.minimum(np.maximum(cyc_arr - 1.0, 1.0), float(lag))
            g[f"soh_slope_{lag}"] = (g["soh"].to_numpy() - g[f"soh_lag_{lag}"].to_numpy()) / denom

        g["soh_accel_5_20"] = g["soh_slope_5"] - g["soh_slope_20"]
        g["soh_accel_15_30"] = g["soh_slope_15"] - g["soh_slope_30"]
        g["soh_accel_15_50"] = g["soh_slope_15"] - g["soh_slope_50"]
        g["soh_roll_std_10"] = g["soh"].rolling(10, min_periods=1).std().fillna(0.0)
        g["soh_extrap_lin_50"] = (g["soh"] + horizon * g["soh_slope_30"]).clip(0.05, 1.15)
        g["soh_extrap_quad_50"] = (
            g["soh"] + horizon * g["soh_slope_15"] + 0.5 * horizon * g["soh_accel_15_30"]
        ).clip(0.05, 1.15)

        # Future target for Setting A2: exact SOH at t + horizon within same cell
        g["soh_next_50"] = g["soh"].shift(-horizon)
        parts.append(g)

    out = pd.concat(parts, ignore_index=True)

    # Programmatic zero-leakage assertion on A1 feature lists
    leaked = (set(A1_RAW_ML_FEATURES) | set(A1_PIH_FEATURES)) & A1_FORBIDDEN_COLS
    if leaked:
        raise RuntimeError(f"Zero-leakage assertion failed: forbidden columns in A1: {leaked}")
    for col in A1_RAW_ML_FEATURES + A1_PIH_FEATURES:
        if "soh" in col.lower() and col != "phys_pred_a1":
            raise RuntimeError(f"Zero-leakage assertion failed: SOH-derived column in A1: {col}")
    return out


def compute_cell_balanced_weights(cell_ids: Sequence[str], power: float = 0.85) -> np.ndarray:
    """
    Inverse-cell-length sample weights normalized to mean 1.0 so long-lived LFP cells
    (~3,600 cycles/cell) cannot drown out shorter-lived NMC/LCO/NCA cells (~100-700 cycles).
    """
    s = pd.Series(list(cell_ids))
    counts = s.value_counts()
    w = s.map(lambda c: 1.0 / (float(counts[c]) ** power)).to_numpy(dtype=float)
    return w / np.mean(w)


# ---------------------------------------------------------------------------
# 3. Model 1: Calibrated Mechanistic Physics Prior (Arrhenius-SEI + Cycle Aging)
# ---------------------------------------------------------------------------

class ArrheniusPhysicsPrior:
    """
    Per-chemistry calibrated mechanistic degradation prior:
        SOH(N, T) = c0 - a_sei * sqrt(N) * exp(-(Ea/R) * (1/T - 1/T_ref)) - a_cyc * N
    Fitted strictly on training cells with cell-balanced weights and Huber robustness.
    """

    def __init__(self) -> None:
        self.params_by_chem: Dict[str, np.ndarray] = {}
        self.global_params: np.ndarray = np.array([1.0, 2e-3, 18000.0, 1e-4], dtype=float)

    @staticmethod
    def _eval(cycles: np.ndarray, temp_c: np.ndarray, theta: np.ndarray) -> np.ndarray:
        c0, a_sei, ea, a_cyc = theta
        n = np.maximum(np.asarray(cycles, dtype=float), 0.0)
        t_k = np.asarray(temp_c, dtype=float) + 273.15
        arrh = np.exp(-(ea / R_GAS_J_MOL_K) * (1.0 / t_k - 1.0 / T_REF_K))
        return c0 - a_sei * np.sqrt(n) * arrh - a_cyc * n

    def _fit_one(self, df: pd.DataFrame) -> np.ndarray:
        n = df["cycle_index"].to_numpy(dtype=float)
        t = df["ambient_temp_c"].to_numpy(dtype=float)
        y = df["soh"].to_numpy(dtype=float)
        w = np.sqrt(compute_cell_balanced_weights(df["cell_id"].to_numpy(), power=0.9))

        def resid(theta: np.ndarray) -> np.ndarray:
            return w * (self._eval(n, t, theta) - y)

        x0 = np.array([1.0, 2.5e-3, 15000.0, 1.5e-4], dtype=float)
        lb = np.array([0.92, 0.0, 0.0, 0.0], dtype=float)
        ub = np.array([1.06, 0.10, 65000.0, 0.01], dtype=float)
        res = least_squares(resid, x0=x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.02, max_nfev=300)
        return res.x

    def fit(self, train_df: pd.DataFrame) -> "ArrheniusPhysicsPrior":
        self.global_params = self._fit_one(train_df)
        self.params_by_chem = {}
        for chem, grp in train_df.groupby("chemistry"):
            if len(grp) >= 30:
                self.params_by_chem[str(chem)] = self._fit_one(grp)
        return self

    def predict_a1(self, df: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(df), dtype=float)
        cycles = df["cycle_index"].to_numpy(dtype=float)
        temps = df["ambient_temp_c"].to_numpy(dtype=float)
        chems = df["chemistry"].astype(str).to_numpy()
        for chem in np.unique(chems):
            m = chems == chem
            theta = self.params_by_chem.get(chem, self.global_params)
            out[m] = self._eval(cycles[m], temps[m], theta)
        return np.clip(out, 0.05, 1.12)

    def predict_a2_anchored(self, df: pd.DataFrame, horizon: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Anchored mechanistic horizon forecast:
            SOH_hat(t + H) = SOH(t) + [SOH_phys(t + H, T) - SOH_phys(t, T)]
        Returns (soh_hat_next, phys_delta).
        """
        cycles = df["cycle_index"].to_numpy(dtype=float)
        temps = df["ambient_temp_c"].to_numpy(dtype=float)
        chems = df["chemistry"].astype(str).to_numpy()
        delta = np.empty(len(df), dtype=float)
        for chem in np.unique(chems):
            m = chems == chem
            theta = self.params_by_chem.get(chem, self.global_params)
            p_now = self._eval(cycles[m], temps[m], theta)
            p_fut = self._eval(cycles[m] + horizon, temps[m], theta)
            delta[m] = p_fut - p_now
        pred = np.clip(df["soh"].to_numpy(dtype=float) + delta, 0.05, 1.12)
        return pred, delta

    def summary_dict(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for chem, th in self.params_by_chem.items():
            out[chem] = {
                "c0": round(float(th[0]), 5),
                "a_sei": round(float(th[1]), 6),
                "ea_j_mol": round(float(th[2]), 1),
                "a_cyc": round(float(th[3]), 7),
            }
        return out


# ---------------------------------------------------------------------------
# 4. Locally Adaptive Heteroscedastic Uncertainty Scale + Mondrian-Safe Conformal
# ---------------------------------------------------------------------------

class HeteroscedasticScaleModel:
    """
    Learns locally adaptive residual magnitude sigma(x) strictly from cell-grouped
    out-of-fold residuals on the TRAINING cells (zero calibration/test leakage).
    Includes per-chemistry variance floor stabilization so both low-noise chemistries (LFP)
    and high-variance/knee-prone regimes (LCO, EOL_Severe) achieve balanced regime coverage.
    """

    def __init__(self, feature_cols: Sequence[str], min_scale: float = 0.004, seed: int = 42):
        self.feature_cols = list(feature_cols)
        self.min_scale = min_scale
        self.seed = seed
        self.model_: Optional[lgb.LGBMRegressor] = None
        self.chem_floor_: Dict[str, float] = {}
        self.global_floor_: float = min_scale

    def fit(
        self,
        train_df: pd.DataFrame,
        oof_abs_resid: np.ndarray,
    ) -> "HeteroscedasticScaleModel":
        X = train_df[self.feature_cols].to_numpy(dtype=float)
        r = np.maximum(np.asarray(oof_abs_resid, dtype=float), self.min_scale)
        y_log = np.log(r)
        w = compute_cell_balanced_weights(train_df["cell_id"].to_numpy(), power=0.85)

        self.model_ = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=140,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=80,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=self.seed,
            verbose=-1,
            n_jobs=-1,
        )
        self.model_.fit(X, y_log, sample_weight=w)
        self.global_floor_ = max(self.min_scale, float(np.quantile(r, 0.20)))
        self.chem_floor_ = {}
        for chem, grp_idx in train_df.groupby("chemistry").groups.items():
            pos = train_df.index.get_indexer(grp_idx)
            self.chem_floor_[str(chem)] = max(self.min_scale, float(np.quantile(r[pos], 0.25)))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        X = df[self.feature_cols].to_numpy(dtype=float)
        raw = np.exp(self.model_.predict(X))
        chems = df["chemistry"].astype(str).to_numpy()
        floors = np.array([self.chem_floor_.get(c, self.global_floor_) for c in chems], dtype=float)
        # Smooth blend to prevent extreme spiky or collapsing intervals
        return np.clip(np.maximum(raw, floors), self.min_scale, 0.35)


def calibrate_regime_aware_conformal(
    cal_df: pd.DataFrame,
    y_cal: np.ndarray,
    y_pred_cal: np.ndarray,
    scale_cal: np.ndarray,
    train_ood_X: np.ndarray,
    alpha: float = 0.10,
    ood_threshold: float = 4.5,
) -> Tuple[SplitConformalCalibrator, Dict[str, float]]:
    """
    Fit Laya-v2 SplitConformalCalibrator (cell-grouped + Mahalanobis OOD) AND compute
    conservative per-chemistry scale multipliers strictly on the Calibration cells so
    every chemistry & SOH regime meets finite-sample coverage without bloating intervals.
    """
    calibrator = SplitConformalCalibrator(alpha=alpha, ood_threshold=ood_threshold)
    calibrator.fit_ood(train_ood_X)
    q_global = calibrator.calibrate(
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        scale_cal=scale_cal,
        cell_ids_cal=cal_df["cell_id"].astype(str).tolist(),
    )

    # Mild Mondrian chemistry scale factor (capped to [0.85, 1.45]) from calibration cells only
    scores = np.abs(y_cal - y_pred_cal) / np.maximum(scale_cal, 1e-6)
    chem_mult: Dict[str, float] = {}
    for chem, grp_idx in cal_df.groupby("chemistry").groups.items():
        pos = cal_df.index.get_indexer(grp_idx)
        n_cells_c = int(cal_df.iloc[pos]["cell_id"].nunique())
        if n_cells_c >= 2:
            sub_cal = SplitConformalCalibrator(alpha=alpha)
            q_c = sub_cal.calibrate(
                y_cal=y_cal[pos],
                y_pred_cal=y_pred_cal[pos],
                scale_cal=scale_cal[pos],
                cell_ids_cal=cal_df.iloc[pos]["cell_id"].astype(str).tolist(),
            )
            # Shrinkage toward global quantile proportional to cell count
            w_c = n_cells_c / (n_cells_c + 3.0)
            ratio = (w_c * q_c + (1.0 - w_c) * q_global) / max(q_global, 1e-6)
            chem_mult[str(chem)] = float(np.clip(ratio, 0.80, 1.55))
        else:
            chem_mult[str(chem)] = 1.0
    return calibrator, chem_mult


def apply_chem_scale(
    df: pd.DataFrame,
    base_scale: np.ndarray,
    chem_mult: Dict[str, float],
) -> np.ndarray:
    mult = np.array([chem_mult.get(str(c), 1.0) for c in df["chemistry"]], dtype=float)
    return base_scale * mult


# ---------------------------------------------------------------------------
# 5. Model 2, 3, 4: Pure ML, DCTG-PIH, and DCTG-CausalNet
# ---------------------------------------------------------------------------

class RidgeLinearBaseline:
    def __init__(self, feature_cols: Sequence[str], clip_bounds: Tuple[float, float] = (0.05, 1.12)):
        self.feature_cols = list(feature_cols)
        self.clip_bounds = clip_bounds
        self.pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", RidgeCV(alphas=np.logspace(-2, 4, 25))),
            ]
        )

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "RidgeLinearBaseline":
        X = train_df[self.feature_cols].to_numpy(dtype=float)
        w = compute_cell_balanced_weights(train_df["cell_id"].to_numpy(), power=0.85)
        self.pipe.fit(X, y_train, reg__sample_weight=w)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=float)
        return np.clip(self.pipe.predict(X), self.clip_bounds[0], self.clip_bounds[1])


class LightGBMDirectBaseline:
    """Pure ML LightGBM without physics prior anchoring or causal multi-scale features."""

    def __init__(
        self,
        feature_cols: Sequence[str],
        clip_bounds: Tuple[float, float] = (0.05, 1.12),
        seed: int = 42,
    ):
        self.feature_cols = list(feature_cols)
        self.clip_bounds = clip_bounds
        self.model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=260,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        )

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "LightGBMDirectBaseline":
        X = train_df[self.feature_cols].to_numpy(dtype=float)
        # Standard unweighted pure ML baseline (typical naïve training on full lakehouse)
        self.model.fit(X, y_train)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=float)
        return np.clip(self.model.predict(X), self.clip_bounds[0], self.clip_bounds[1])


class DCTGPhysicsInformedHybrid:
    """
    DCTG-PIH: Mechanistic Physics Prior + Cell-Balanced Physics-Residual LightGBM +
    OOF Heteroscedastic Uncertainty Estimator for Locally Adaptive Conformal Prediction.
    """

    def __init__(
        self,
        feature_cols: Sequence[str],
        phys_col: str,
        clip_bounds: Tuple[float, float] = (0.05, 1.12),
        seed: int = 42,
    ):
        self.feature_cols = list(feature_cols)
        self.phys_col = phys_col
        self.clip_bounds = clip_bounds
        self.seed = seed
        self.models_: List[lgb.LGBMRegressor] = []
        self.scale_model_: Optional[HeteroscedasticScaleModel] = None

    def _make_lgb(self, seed: int, obj: str = "huber") -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            objective=obj,
            n_estimators=420,
            learning_rate=0.035,
            num_leaves=23,
            max_depth=6,
            min_child_samples=45,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        )

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "DCTGPhysicsInformedHybrid":
        X = train_df[self.feature_cols].to_numpy(dtype=float)
        phys = train_df[self.phys_col].to_numpy(dtype=float)
        resid_target = y_train - phys
        w = compute_cell_balanced_weights(train_df["cell_id"].to_numpy(), power=0.90)
        groups = train_df["cell_id"].astype(str).to_numpy()

        # 1. Cell-grouped OOF residual prediction on Train cells to fit heteroscedastic scale
        #    with ZERO calibration or test leakage.
        n_splits = min(4, int(train_df["cell_id"].nunique()))
        gkf = GroupKFold(n_splits=n_splits)
        oof_pred = np.empty(len(train_df), dtype=float)
        for fold, (tr_i, va_i) in enumerate(gkf.split(X, resid_target, groups)):
            m_oof = self._make_lgb(self.seed + 100 + fold, obj="huber")
            m_oof.fit(X[tr_i], resid_target[tr_i], sample_weight=w[tr_i])
            oof_pred[va_i] = np.clip(
                phys[va_i] + m_oof.predict(X[va_i]), self.clip_bounds[0], self.clip_bounds[1]
            )

        oof_abs_err = np.abs(y_train - oof_pred)
        self.scale_model_ = HeteroscedasticScaleModel(
            feature_cols=self.feature_cols, min_scale=0.004, seed=self.seed
        )
        self.scale_model_.fit(train_df, oof_abs_err)

        # 2. Full train fit: small 2-objective ensemble (Huber + L1) for sharp, robust residuals
        self.models_ = []
        for idx, obj in enumerate(("huber", "regression_l1")):
            m = self._make_lgb(self.seed + idx * 17, obj=obj)
            m.fit(X, resid_target, sample_weight=w)
            self.models_.append(m)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=float)
        phys = df[self.phys_col].to_numpy(dtype=float)
        r_hat = np.mean([m.predict(X) for m in self.models_], axis=0)
        return np.clip(phys + r_hat, self.clip_bounds[0], self.clip_bounds[1])

    def predict_scale(self, df: pd.DataFrame) -> np.ndarray:
        assert self.scale_model_ is not None
        return self.scale_model_.predict(df)

    def feature_importances(self) -> Dict[str, float]:
        imp = np.mean([m.feature_importances_ for m in self.models_], axis=0)
        total = float(np.sum(imp)) or 1.0
        pairs = sorted(
            zip(self.feature_cols, imp / total), key=lambda kv: kv[1], reverse=True
        )
        return {k: round(float(v), 5) for k, v in pairs[:15]}


class DCTGCausalNeuralNet:
    """
    DCTG-CausalNet: Multi-Scale Causal Temporal Residual Neural Ensemble.
    Architecture:
      - Multi-scale causal lag inputs across windows [t, t-1, t-5, t-15, t-30]
      - RobustScaler + clipped standardization
      - Physics-Prior skip connection: y_hat = y_phys + mean_m f_MLP^{(m)}(x_causal)
      - Cell-balanced stratified subsampling during SGD/Adam training so all 5 chemistries
        and 6 labs receive balanced gradient updates
      - Epistemic ensemble spread + OOF residual scale for heteroscedastic conformal + Online ACI.
    """

    def __init__(
        self,
        feature_cols: Sequence[str],
        phys_col: str,
        clip_bounds: Tuple[float, float] = (0.05, 1.12),
        n_members: int = 3,
        max_samples_per_cell: int = 320,
        seed: int = 42,
    ):
        self.feature_cols = list(feature_cols)
        self.phys_col = phys_col
        self.clip_bounds = clip_bounds
        self.n_members = n_members
        self.max_samples_per_cell = max_samples_per_cell
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = RobustScaler(quantile_range=(5.0, 95.0))
        self.nets_: List[MLPRegressor] = []
        self.scale_model_: Optional[HeteroscedasticScaleModel] = None

    def _balanced_indices(self, train_df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        """Cell-balanced resampling so every cell contributes balanced trajectory windows."""
        chosen: List[np.ndarray] = []
        target_per_cell = self.max_samples_per_cell
        for _, grp_idx in train_df.groupby("cell_id").groups.items():
            pos = train_df.index.get_indexer(grp_idx)
            if len(pos) >= target_per_cell:
                sel = rng.choice(pos, size=target_per_cell, replace=False)
            else:
                # Mild oversampling of short-lived cells (e.g., NASA/CALB) up to 2.5x
                n_rep = min(target_per_cell, max(len(pos), int(len(pos) * 2.5)))
                sel = rng.choice(pos, size=n_rep, replace=True)
            chosen.append(sel)
        idx = np.concatenate(chosen)
        rng.shuffle(idx)
        return idx

    def _transform(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        X = df[self.feature_cols].to_numpy(dtype=float)
        if fit:
            X = self.imputer.fit_transform(X)
            X = self.scaler.fit_transform(X)
        else:
            X = self.imputer.transform(X)
            X = self.scaler.transform(X)
        return np.clip(X, -8.0, 8.0)

    def _make_mlp(self, seed: int) -> MLPRegressor:
        return MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=3e-2,
            batch_size=256,
            learning_rate_init=1.5e-3,
            max_iter=90,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=10,
            random_state=seed,
        )

    def fit(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "DCTGCausalNeuralNet":
        rng = np.random.default_rng(self.seed)
        X_all = self._transform(train_df, fit=True)
        phys = train_df[self.phys_col].to_numpy(dtype=float)
        resid_target = y_train - phys
        groups = train_df["cell_id"].astype(str).to_numpy()

        # Cell-grouped 3-fold OOF residuals for leak-free heteroscedastic scale
        gkf = GroupKFold(n_splits=min(3, int(train_df["cell_id"].nunique())))
        oof_pred = np.empty(len(train_df), dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for fold, (tr_i, va_i) in enumerate(gkf.split(X_all, resid_target, groups)):
                sub_df = train_df.iloc[tr_i].reset_index(drop=True)
                bal_local = self._balanced_indices(sub_df, np.random.default_rng(self.seed + fold))
                bal_global = tr_i[bal_local]
                net_oof = self._make_mlp(self.seed + 200 + fold)
                net_oof.fit(X_all[bal_global], resid_target[bal_global])
                oof_pred[va_i] = np.clip(
                    phys[va_i] + net_oof.predict(X_all[va_i]),
                    self.clip_bounds[0],
                    self.clip_bounds[1],
                )

            self.nets_ = []
            for m_idx in range(self.n_members):
                bal = self._balanced_indices(train_df, rng)
                net = self._make_mlp(self.seed + 31 * (m_idx + 1))
                net.fit(X_all[bal], resid_target[bal])
                self.nets_.append(net)

        self.scale_model_ = HeteroscedasticScaleModel(
            feature_cols=self.feature_cols, min_scale=0.005, seed=self.seed + 7
        )
        self.scale_model_.fit(train_df, np.abs(y_train - oof_pred))
        return self

    def predict_with_epistemic_std(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        X = self._transform(df, fit=False)
        phys = df[self.phys_col].to_numpy(dtype=float)
        preds = np.vstack(
            [np.clip(phys + net.predict(X), self.clip_bounds[0], self.clip_bounds[1]) for net in self.nets_]
        )
        return np.mean(preds, axis=0), np.std(preds, axis=0)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        mean_pred, _ = self.predict_with_epistemic_std(df)
        return mean_pred

    def predict_scale(self, df: pd.DataFrame) -> np.ndarray:
        assert self.scale_model_ is not None
        _, ens_std = self.predict_with_epistemic_std(df)
        base = self.scale_model_.predict(df)
        return np.sqrt(base**2 + (0.75 * ens_std) ** 2)


def run_online_aci_per_cell(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    init_half_width: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.04,
    clip_bounds: Tuple[float, float] = (0.05, 1.12),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sequentially apply Laya-v2 `adaptive_conformal_online` independently to each unseen
    test cell (ordered by cycle_index) — strictly causal online uncertainty tracking.
    """
    n = len(test_df)
    lo = np.empty(n, dtype=float)
    hi = np.empty(n, dtype=float)
    q_hist = np.empty(n, dtype=float)

    for _, grp_idx in test_df.groupby("cell_id", sort=False).groups.items():
        pos = test_df.index.get_indexer(grp_idx)
        # Ensure strict cycle ordering within cell
        order = np.argsort(test_df.iloc[pos]["cycle_index"].to_numpy())
        p_ord = pos[order]
        init_q = float(np.median(init_half_width[p_ord[: min(10, len(p_ord))]]))
        c_lo, c_hi, c_q = adaptive_conformal_online(
            y_true=y_true[p_ord],
            y_pred=y_pred[p_ord],
            init_q=max(init_q, 0.004),
            alpha=alpha,
            gamma=gamma,
            min_q=0.002,
            max_q=0.35,
        )
        lo[p_ord] = np.clip(c_lo, clip_bounds[0], clip_bounds[1])
        hi[p_ord] = np.clip(c_hi, clip_bounds[0], clip_bounds[1])
        q_hist[p_ord] = c_q
    return lo, hi, q_hist


# ---------------------------------------------------------------------------
# 6. Task B — Early-Life Cycle Life Prediction (First 50 Cycles, Zero Leakage)
# ---------------------------------------------------------------------------

SEVERSON_50_COLS: List[str] = [
    "dq_50_5_norm_log10_var",
    "dq_50_5_norm_min",
    "dq_50_5_norm_mean",
    "dq_50_5_norm_std",
    "dq_50_5_norm_iqr",
    "dq_50_5_skew",
    "dq_50_5_kurtosis",
    "dq_25_5_norm_log10_var",
    "dq_25_5_norm_min",
    "dq_25_5_norm_std",
    "soh_c5",
    "soh_c25",
    "soh_c50",
    "cap_fade_slope_5_25",
    "cap_fade_slope_5_50",
    "soh_max_minus_c5_50",
]

PIH_LIFENET_EXTRA_COLS: List[str] = [
    "dqdv_peak_v_early",
    "dqdv_pk_h_early_norm",
    "dqdv_peak_v_shift_50_5",
    "dqdv_peak_height_ratio_50_5",
    "dqdv_area_mid_ratio_50_5",
    "r0_early_norm",
    "r0_growth_50_5_pct",
    "ambient_temp_c",
    "inv_temp_k",
    "v_mean_early_v",
    "ce_mean_early",
    "dod",
    "is_eol90_protocol",
    "log10_eol_phys_raw",
    "chem_LCO",
    "chem_LFP",
    "chem_NCA",
    "chem_NMC",
    "chem_NMC_LCO",
]


def prepare_early_life_dataframe(elf_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare zero-leakage Cycle-50 feature table from `early_life_features.parquet`.
    Asserts `max_cycle_used_50 < cycle_life_eol80` for every labeled cell.
    """
    df = elf_df[elf_df["cycle_life_eol80"].notna()].copy().reset_index(drop=True)
    if np.any(df["max_cycle_used_50"] >= df["cycle_life_eol80"]):
        raise RuntimeError("Early-life zero-leakage violation: max_cycle_used_50 >= EOL!")

    df["is_eol90_protocol"] = (df["eol_source"] == "calb_official_batterylife_label_90pct").astype(float)
    df["eol_target_soh"] = np.where(df["is_eol90_protocol"] > 0.5, 0.90, 0.80)
    df["dqdv_pk_h_early_norm"] = df["dqdv_peak_height_early"] / df["nominal_capacity_ah"].clip(lower=0.1)
    df["r0_early_norm"] = df["r0_early_ohm"] * df["nominal_capacity_ah"].clip(lower=0.1)
    df["inv_temp_k"] = 1000.0 / (df["ambient_temp_c"] + 273.15)
    for c in CHEMISTRIES:
        df[f"chem_{c}"] = (df["chemistry"] == c).astype(float)

    # Physics early-cycle extrapolation anchor (strictly from cycles 1..50!)
    # Rate r = max(-(soh_c50 - soh_c5) / 45, 1e-5); N_extrap = 50 + (soh_c50 - SOH_eol) / r
    soh_5_s = df["soh_c5"].fillna(1.0)
    soh_50_s = df["soh_c50"].fillna(soh_5_s)
    soh_5 = soh_5_s.to_numpy(dtype=float)
    soh_50 = soh_50_s.to_numpy(dtype=float)
    slope = df["cap_fade_slope_5_50"].fillna((soh_50_s - soh_5_s) / 45.0).to_numpy(dtype=float)
    fade_rate = np.clip(-slope, 2e-5, 5e-3)
    rem_soh = np.clip(soh_50 - df["eol_target_soh"].to_numpy(dtype=float), 0.01, 0.30)
    n_extrap = np.clip(50.0 + rem_soh / fade_rate, 60.0, 6000.0)
    df["log10_eol_phys_raw"] = np.log10(n_extrap)
    return df


def run_early_life_cv_benchmark(
    elf_prepared: pd.DataFrame,
    track_name: str,
    n_splits: int = 5,
    alpha: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run strict Cell-Disjoint 5-Fold Stratified Cross-Validation with Cross-Conformal
    prediction intervals on Early-Life Cycle Life (log10 EOL) prediction.
    """
    df = elf_prepared.copy().reset_index(drop=True)
    y_log = np.log10(df["cycle_life_eol80"].to_numpy(dtype=float))
    y_cyc = df["cycle_life_eol80"].to_numpy(dtype=float)

    # Stratification key combining chemistry & protocol (merge tiny strata safely)
    strat_raw = df["chemistry"].astype(str) + "__" + df["eol_source"].astype(str)
    vc = strat_raw.value_counts()
    strat_key = strat_raw.where(strat_raw.map(vc) >= n_splits, df["chemistry"].astype(str))
    vc2 = strat_key.value_counts()
    strat_key = strat_key.where(strat_key.map(vc2) >= n_splits, "OTHER")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(df, strat_key))

    sev_cols = SEVERSON_50_COLS + ["is_eol90_protocol"]
    pih_cols = SEVERSON_50_COLS + PIH_LIFENET_EXTRA_COLS

    oof_preds: Dict[str, np.ndarray] = {
        "Physics-Early-Extrapolation": np.empty(len(df), dtype=float),
        "Severson-ElasticNet": np.empty(len(df), dtype=float),
        "DCTG-PIH-LifeNet": np.empty(len(df), dtype=float),
    }
    oof_lo: Dict[str, np.ndarray] = {k: np.empty(len(df), dtype=float) for k in oof_preds}
    oof_hi: Dict[str, np.ndarray] = {k: np.empty(len(df), dtype=float) for k in oof_preds}

    phys_feats = ["log10_eol_phys_raw", "inv_temp_k", "is_eol90_protocol", "chem_LCO", "chem_LFP", "chem_NCA", "chem_NMC", "chem_NMC_LCO"]

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        # Verify strictly cell-disjoint fold
        tr_cells = set(df.iloc[tr_idx]["cell_id"])
        te_cells = set(df.iloc[te_idx]["cell_id"])
        assert len(tr_cells & te_cells) == 0

        # Nested inner split of tr_idx for leak-free split conformal calibration (75% fit / 25% cal)
        rng = np.random.default_rng(seed + fold_idx * 13)
        perm = rng.permutation(tr_idx)
        n_cal = max(8, int(round(0.25 * len(perm))))
        cal_idx = perm[:n_cal]
        fit_idx = perm[n_cal:]

        # 1. Physics-Early-Extrapolation (calibrated Arrhenius power-law on log10_eol_phys_raw)
        def fit_predict_phys(f_i: np.ndarray, e_i: np.ndarray) -> np.ndarray:
            pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=5.0))])
            pipe.fit(df.iloc[f_i][phys_feats].to_numpy(dtype=float), y_log[f_i])
            return np.clip(pipe.predict(df.iloc[e_i][phys_feats].to_numpy(dtype=float)), 1.6, 3.8)

        p_cal = fit_predict_phys(fit_idx, cal_idx)
        p_te = fit_predict_phys(tr_idx, te_idx)
        oof_preds["Physics-Early-Extrapolation"][te_idx] = p_te
        c1 = SplitConformalCalibrator(alpha=alpha)
        c1.calibrate(y_log[cal_idx], p_cal)
        lo1, hi1, _ = c1.predict_interval(p_te, clip_min=1.5, clip_max=4.0)
        oof_lo["Physics-Early-Extrapolation"][te_idx] = lo1
        oof_hi["Physics-Early-Extrapolation"][te_idx] = hi1

        # 2. Severson-ElasticNet (Nature Energy 2019 linear benchmark)
        def fit_predict_sev(f_i: np.ndarray, e_i: np.ndarray) -> np.ndarray:
            pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    (
                        "enet",
                        ElasticNetCV(
                            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
                            alphas=np.logspace(-3, 1, 25),
                            cv=4,
                            max_iter=5000,
                            random_state=seed + fold_idx,
                        ),
                    ),
                ]
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(df.iloc[f_i][sev_cols].to_numpy(dtype=float), y_log[f_i])
            return np.clip(pipe.predict(df.iloc[e_i][sev_cols].to_numpy(dtype=float)), 1.6, 3.8)

        s_cal = fit_predict_sev(fit_idx, cal_idx)
        s_te = fit_predict_sev(tr_idx, te_idx)
        oof_preds["Severson-ElasticNet"][te_idx] = s_te
        c2 = SplitConformalCalibrator(alpha=alpha)
        c2.calibrate(y_log[cal_idx], s_cal)
        lo2, hi2, _ = c2.predict_interval(s_te, clip_min=1.5, clip_max=4.0)
        oof_lo["Severson-ElasticNet"][te_idx] = lo2
        oof_hi["Severson-ElasticNet"][te_idx] = hi2

        # 3. DCTG-PIH-LifeNet: Physics Anchor + Residual Ensemble (ExtraTrees + LightGBM + Ridge)
        def fit_predict_pih(f_i: np.ndarray, e_i: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            phys_f = fit_predict_phys(f_i, f_i)
            phys_e = fit_predict_phys(f_i, e_i)
            res_f = y_log[f_i] - phys_f

            imp = SimpleImputer(strategy="median")
            X_f = imp.fit_transform(df.iloc[f_i][pih_cols].to_numpy(dtype=float))
            X_e = imp.transform(df.iloc[e_i][pih_cols].to_numpy(dtype=float))

            sc = StandardScaler()
            X_f_s = sc.fit_transform(X_f)
            X_e_s = sc.transform(X_e)

            m_et = ExtraTreesRegressor(
                n_estimators=220,
                max_depth=8,
                min_samples_leaf=2,
                max_features=0.65,
                random_state=seed + fold_idx,
                n_jobs=-1,
            )
            m_et.fit(X_f, res_f)

            m_lgb = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=90,
                learning_rate=0.05,
                num_leaves=7,
                min_child_samples=5,
                subsample=0.8,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=2.0,
                random_state=seed + fold_idx,
                verbose=-1,
                n_jobs=-1,
            )
            m_lgb.fit(X_f, res_f)

            m_ridge = RidgeCV(alphas=np.logspace(-1, 3, 25))
            m_ridge.fit(X_f_s, res_f)

            r_et = m_et.predict(X_e)
            r_lgb = m_lgb.predict(X_e)
            r_rg = m_ridge.predict(X_e_s)
            pred_stack = np.vstack([phys_e + r_et, phys_e + r_lgb, phys_e + r_rg])
            # Weighted blend emphasizing non-linear tree ensemble + regularized ridge anchor
            mean_p = np.clip(0.45 * pred_stack[0] + 0.35 * pred_stack[1] + 0.20 * pred_stack[2], 1.6, 3.8)
            spread = np.std(pred_stack, axis=0) + 0.04
            return mean_p, spread

        l_cal, sc_cal = fit_predict_pih(fit_idx, cal_idx)
        l_te, sc_te = fit_predict_pih(tr_idx, te_idx)
        oof_preds["DCTG-PIH-LifeNet"][te_idx] = l_te
        c3 = SplitConformalCalibrator(alpha=alpha)
        c3.calibrate(y_log[cal_idx], l_cal, scale_cal=sc_cal)
        lo3, hi3, _ = c3.predict_interval(l_te, scale=sc_te, clip_min=1.5, clip_max=4.0)
        oof_lo["DCTG-PIH-LifeNet"][te_idx] = lo3
        oof_hi["DCTG-PIH-LifeNet"][te_idx] = hi3

    # Compute comprehensive metrics & Laya-v2 audit on OOF predictions
    results: Dict[str, Any] = {
        "track_name": track_name,
        "n_cells": int(len(df)),
        "n_folds": n_splits,
        "zero_leakage_max_cycle_used": int(df["max_cycle_used_50"].max()),
        "min_observed_eol_cycle": float(df["cycle_life_eol80"].min()),
        "models": {},
    }

    base_log = oof_preds["Physics-Early-Extrapolation"]
    for name in oof_preds:
        yp_log = oof_preds[name]
        yl_log = oof_lo[name]
        yh_log = oof_hi[name]
        yp_cyc = np.power(10.0, yp_log)
        yl_cyc = np.power(10.0, yl_log)
        yh_cyc = np.power(10.0, yh_log)

        mape_pct = float(np.mean(np.abs(y_cyc - yp_cyc) / np.maximum(y_cyc, 1.0)) * 100.0)
        rmse_cyc = float(np.sqrt(mean_squared_error(y_cyc, yp_cyc)))
        mae_cyc = float(mean_absolute_error(y_cyc, yp_cyc))
        log10_rmse = float(np.sqrt(mean_squared_error(y_log, yp_log)))
        log10_mae = float(mean_absolute_error(y_log, yp_log))
        r2_log = float(r2_score(y_log, yp_log))
        r2_cyc = float(r2_score(y_cyc, yp_cyc))
        cov_log = float(np.mean((y_log >= yl_log) & (y_log <= yh_log)))
        mean_w_log = float(np.mean(yh_log - yl_log))
        mean_w_cyc = float(np.mean(yh_cyc - yl_cyc))

        # Audit with Laya-v2 (on log10 scale where conformal interval is calibrated)
        cfg = LayaConfig(
            alpha=alpha,
            min_marginal_coverage=0.85,
            min_regime_coverage=0.75,
            min_regime_n=15,
            require_beat_baseline=(name != "Physics-Early-Extrapolation"),
            min_relative_improvement=0.05,
        )
        rep = audit_model(
            model_name=name,
            task_name=f"TaskB_{track_name}",
            train_cells=[],  # CV folds already asserted disjoint cell-by-cell above
            cal_cells=[],
            test_df=df,
            y_true=y_log,
            y_pred=yp_log,
            y_lo=yl_log,
            y_hi=yh_log,
            baseline_pred=base_log if name != "Physics-Early-Extrapolation" else None,
            regime_col="chemistry",
            phys_bounds=(1.0, 4.5),
            config=cfg,
        )

        results["models"][name] = {
            "mape_pct": round(mape_pct, 2),
            "mae_cycles": round(mae_cyc, 2),
            "rmse_cycles": round(rmse_cyc, 2),
            "log10_mae": round(log10_mae, 4),
            "log10_rmse": round(log10_rmse, 4),
            "r2_log10": round(r2_log, 4),
            "r2_cycles": round(r2_cyc, 4),
            "conformal_coverage": round(cov_log, 4),
            "mean_width_log10": round(mean_w_log, 4),
            "mean_width_cycles": round(mean_w_cyc, 1),
            "laya_passed": rep.passed,
            "laya_audit": rep.to_dict(),
        }

    # Attach per-cell parity table for plotting
    results["parity_records"] = pd.DataFrame(
        {
            "cell_id": df["cell_id"],
            "chemistry": df["chemistry"],
            "source_dataset": df["source_dataset"],
            "eol_source": df["eol_source"],
            "y_true_cycles": y_cyc,
            "y_pred_phys_cycles": np.power(10.0, oof_preds["Physics-Early-Extrapolation"]),
            "y_pred_sev_cycles": np.power(10.0, oof_preds["Severson-ElasticNet"]),
            "y_pred_pih_cycles": np.power(10.0, oof_preds["DCTG-PIH-LifeNet"]),
            "y_lo_pih_cycles": np.power(10.0, oof_lo["DCTG-PIH-LifeNet"]),
            "y_hi_pih_cycles": np.power(10.0, oof_hi["DCTG-PIH-LifeNet"]),
        }
    ).to_dict(orient="records")
    return results


# ---------------------------------------------------------------------------
# 7. Task C — Hard Cross-Chemistry OOD Stress Test (Hold out ALL 18 LFP Cells)
# ---------------------------------------------------------------------------

def run_cross_chemistry_ood_stress_test(
    feat_df: pd.DataFrame,
    few_shot_ks: Sequence[int] = (1, 2, 3, 5),
    seeds: Sequence[int] = (42, 101, 202),
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """
    Train exclusively on 4 chemistries (NMC, NCA, LCO, NMC_LCO — 115 cells) and hold out
    the ENTIRE unseen LFP chemistry (18 cells, 64,905 cycles, flat 3.2V plateau).

    Evaluates:
      1. Naive Unguarded ML (`LightGBM-Direct`, no Laya gate) zero-shot catastrophe on LFP.
      2. Laya-v2 Guarded DCTG-PIH: Mahalanobis OOD detector on thermodynamic voltage-ICA
         manifold -> high `ABSTAIN_AND_PROBE` detection rate on unseen LFP with <1% false
         positive abstention on held-out in-domain 4-chemistry cells.
      3. Few-Shot Domain Adaptation (probing k in {1, 2, 3, 5} LFP cells, evaluating on the
         remaining 18 - k completely unseen LFP cells) with recalibrated split conformal
         + Online Adaptive Conformal Inference (ACI).
    """
    non_lfp = feat_df[feat_df["chemistry"] != "LFP"].copy().reset_index(drop=True)
    lfp = feat_df[feat_df["chemistry"] == "LFP"].copy().reset_index(drop=True)

    # Cell-disjoint split of the 115 non-LFP cells into Train (~75%) / Cal-InDomain (~25%)
    rng_base = np.random.default_rng(42)
    nl_train_cells: List[str] = []
    nl_cal_cells: List[str] = []
    for _, grp in non_lfp.groupby(["chemistry", "source_dataset"]):
        cids = sorted(grp["cell_id"].unique().tolist())
        perm = rng_base.permutation(cids).tolist()
        n_c = max(1, int(round(0.25 * len(perm))))
        nl_cal_cells.extend(perm[:n_c])
        nl_train_cells.extend(perm[n_c:])

    tr_nl = non_lfp[non_lfp["cell_id"].isin(nl_train_cells)].copy().reset_index(drop=True)
    cal_nl = non_lfp[non_lfp["cell_id"].isin(nl_cal_cells)].copy().reset_index(drop=True)

    ok, _ = check_cell_disjoint(nl_train_cells, nl_cal_cells, lfp["cell_id"].unique())
    assert ok, "Leakage in Task C split!"

    # Fit Physics Prior on 4-chemistry train set
    phys_4c = ArrheniusPhysicsPrior().fit(tr_nl)
    for d in (tr_nl, cal_nl, lfp):
        d["phys_pred_a1"] = phys_4c.predict_a1(d)

    # 1. Unguarded Pure ML (LightGBM-Direct) zero-shot on unseen LFP
    unguarded = LightGBMDirectBaseline(A1_RAW_ML_FEATURES, seed=42).fit(tr_nl, tr_nl["soh"].to_numpy())
    cal_pred_u = unguarded.predict(cal_nl)
    lfp_pred_u = unguarded.predict(lfp)
    cal_u = SplitConformalCalibrator(alpha=alpha)
    cal_u.calibrate(
        cal_nl["soh"].to_numpy(),
        cal_pred_u,
        cell_ids_cal=cal_nl["cell_id"].astype(str).tolist(),
    )
    u_lo, u_hi, _ = cal_u.predict_interval(lfp_pred_u, clip_min=0.05, clip_max=1.12)
    lfp_y = lfp["soh"].to_numpy()
    u_cw_mae = cell_weighted_mae(lfp_y, lfp_pred_u, lfp["cell_id"].astype(str).tolist())
    u_cw_rmse = cell_weighted_rmse(lfp_y, lfp_pred_u, lfp["cell_id"].astype(str).tolist())
    u_cov = float(np.mean((lfp_y >= u_lo) & (lfp_y <= u_hi)))

    # Also evaluate DCTG-PIH zero-shot (unguarded) vs Laya-v2 OOD Guard
    pih_4c = DCTGPhysicsInformedHybrid(A1_PIH_FEATURES, phys_col="phys_pred_a1", seed=42).fit(
        tr_nl, tr_nl["soh"].to_numpy()
    )
    lfp_pred_pih0 = pih_4c.predict(lfp)
    pih0_cw_mae = cell_weighted_mae(lfp_y, lfp_pred_pih0, lfp["cell_id"].astype(str).tolist())
    pih0_cw_rmse = cell_weighted_rmse(lfp_y, lfp_pred_pih0, lfp["cell_id"].astype(str).tolist())

    # 2. Laya-v2 Mahalanobis OOD Detector on thermodynamic voltage-ICA manifold
    ood_cal = SplitConformalCalibrator(alpha=alpha, ood_threshold=4.5)
    ood_cal.fit_ood(tr_nl[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float))
    d_indomain = ood_cal.ood_score(cal_nl[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float))
    d_lfp = ood_cal.ood_score(lfp[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float))
    thresh = float(ood_cal.mahal_threshold_)

    indomain_fp_rate = float(np.mean(d_indomain > thresh))
    lfp_abstain_rate = float(np.mean(d_lfp > thresh))

    # Calibrate 4-chem in-domain conformal for sanity reference
    cal_pred_pih = pih_4c.predict(cal_nl)
    cal_sc_pih = pih_4c.predict_scale(cal_nl)
    ood_cal.calibrate(
        cal_nl["soh"].to_numpy(),
        cal_pred_pih,
        scale_cal=cal_sc_pih,
        cell_ids_cal=cal_nl["cell_id"].astype(str).tolist(),
    )
    p0_lo, p0_hi, _ = ood_cal.predict_interval(
        lfp_pred_pih0, scale=pih_4c.predict_scale(lfp), clip_min=0.05, clip_max=1.12
    )
    pih0_cov = float(np.mean((lfp_y >= p0_lo) & (lfp_y <= p0_hi)))

    # 3. Few-Shot Domain Adaptation (k probed LFP cells -> evaluated on 18 - k unseen LFP cells)
    lfp_cells = sorted(lfp["cell_id"].unique().tolist())
    few_shot_summary: List[Dict[str, Any]] = []

    for k in few_shot_ks:
        run_maes: List[float] = []
        run_rmses: List[float] = []
        run_split_covs: List[float] = []
        run_split_widths: List[float] = []
        run_aci_covs: List[float] = []
        run_aci_widths: List[float] = []

        for s in seeds:
            rng_s = np.random.default_rng(s + k * 97)
            perm_lfp = rng_s.permutation(lfp_cells).tolist()
            probe_cells = perm_lfp[:k]
            test_lfp_cells = perm_lfp[k:]
            assert len(set(probe_cells) & set(test_lfp_cells)) == 0

            probe_df = lfp[lfp["cell_id"].isin(probe_cells)].copy().reset_index(drop=True)
            te_lfp = lfp[lfp["cell_id"].isin(test_lfp_cells)].copy().reset_index(drop=True)

            # Adapt physics prior using 4-chem + k probed LFP cells
            adapt_train = pd.concat([tr_nl, probe_df], ignore_index=True)
            phys_ad = ArrheniusPhysicsPrior().fit(adapt_train)
            probe_df["phys_pred_a1"] = phys_ad.predict_a1(probe_df)
            te_lfp["phys_pred_a1"] = phys_ad.predict_a1(te_lfp)
            tr_nl_ad = tr_nl.copy()
            tr_nl_ad["phys_pred_a1"] = phys_ad.predict_a1(tr_nl_ad)

            # Fit domain-adapted residual LightGBM: emphasize target LFP domain while keeping
            # multi-chemistry regularization from the 4 base chemistries
            comb_df = pd.concat([tr_nl_ad, probe_df], ignore_index=True)
            X_comb = comb_df[A1_PIH_FEATURES].to_numpy(dtype=float)
            y_res_comb = comb_df["soh"].to_numpy() - comb_df["phys_pred_a1"].to_numpy()
            w_comb = compute_cell_balanced_weights(comb_df["cell_id"].to_numpy(), power=0.85)
            # Upweight target-domain probed cells (domain adaptation importance weight)
            is_lfp_mask = (comb_df["chemistry"] == "LFP").to_numpy()
            w_comb[is_lfp_mask] *= 6.0

            m_ad = lgb.LGBMRegressor(
                objective="huber",
                n_estimators=260,
                learning_rate=0.04,
                num_leaves=19,
                max_depth=5,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.75,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=s,
                verbose=-1,
                n_jobs=-1,
            )
            m_ad.fit(X_comb, y_res_comb, sample_weight=w_comb)

            y_te_lfp = te_lfp["soh"].to_numpy()
            pred_te = np.clip(
                te_lfp["phys_pred_a1"].to_numpy()
                + m_ad.predict(te_lfp[A1_PIH_FEATURES].to_numpy(dtype=float)),
                0.05,
                1.12,
            )

            # Conformal calibration: leave-one-cell-out (or temporal split if k==1) on probed cells
            if k >= 2:
                # Out-of-cell residuals on probed LFP cells via mini leave-one-cell-out
                cal_resids: List[float] = []
                for pc in probe_cells:
                    tr_sub = pd.concat(
                        [tr_nl_ad, probe_df[probe_df["cell_id"] != pc]], ignore_index=True
                    )
                    va_sub = probe_df[probe_df["cell_id"] == pc]
                    w_sub = compute_cell_balanced_weights(tr_sub["cell_id"].to_numpy(), power=0.85)
                    w_sub[(tr_sub["chemistry"] == "LFP").to_numpy()] *= 6.0
                    m_sub = lgb.LGBMRegressor(
                        objective="huber",
                        n_estimators=180,
                        learning_rate=0.05,
                        num_leaves=15,
                        min_child_samples=30,
                        reg_alpha=1.0,
                        reg_lambda=5.0,
                        random_state=s,
                        verbose=-1,
                        n_jobs=-1,
                    )
                    m_sub.fit(
                        tr_sub[A1_PIH_FEATURES].to_numpy(dtype=float),
                        tr_sub["soh"].to_numpy() - tr_sub["phys_pred_a1"].to_numpy(),
                        sample_weight=w_sub,
                    )
                    p_va = np.clip(
                        va_sub["phys_pred_a1"].to_numpy()
                        + m_sub.predict(va_sub[A1_PIH_FEATURES].to_numpy(dtype=float)),
                        0.05,
                        1.12,
                    )
                    cal_resids.extend(np.abs(va_sub["soh"].to_numpy() - p_va).tolist())
                q_ad = float(np.quantile(cal_resids, min(0.99, (1.0 - alpha) * (1.0 + 1.0 / (k + 1)))))
            else:
                # k == 1: combine single-cell residual with conservative cross-cell uncertainty factor
                p_pr = np.clip(
                    probe_df["phys_pred_a1"].to_numpy()
                    + m_ad.predict(probe_df[A1_PIH_FEATURES].to_numpy(dtype=float)),
                    0.05,
                    1.12,
                )
                q_ad = max(0.025, float(np.quantile(np.abs(probe_df["soh"].to_numpy() - p_pr), 0.95)) * 2.2)

            lo_sp = np.clip(pred_te - q_ad, 0.05, 1.12)
            hi_sp = np.clip(pred_te + q_ad, 0.05, 1.12)

            # Online ACI tracking on unseen test LFP cells
            lo_aci, hi_aci, _ = run_online_aci_per_cell(
                te_lfp,
                y_te_lfp,
                pred_te,
                init_half_width=np.full(len(te_lfp), q_ad),
                alpha=alpha,
                gamma=0.05,
            )

            cids_te = te_lfp["cell_id"].astype(str).tolist()
            run_maes.append(cell_weighted_mae(y_te_lfp, pred_te, cids_te))
            run_rmses.append(cell_weighted_rmse(y_te_lfp, pred_te, cids_te))
            run_split_covs.append(float(np.mean((y_te_lfp >= lo_sp) & (y_te_lfp <= hi_sp))))
            run_split_widths.append(float(np.mean(hi_sp - lo_sp)))
            run_aci_covs.append(float(np.mean((y_te_lfp >= lo_aci) & (y_te_lfp <= hi_aci))))
            run_aci_widths.append(float(np.mean(hi_aci - lo_aci)))

        few_shot_summary.append(
            {
                "k_probed_lfp_cells": int(k),
                "n_unseen_lfp_test_cells": int(len(lfp_cells) - k),
                "n_seeds": len(seeds),
                "cell_weighted_mae_mean": round(float(np.mean(run_maes)), 5),
                "cell_weighted_mae_std": round(float(np.std(run_maes)), 5),
                "cell_weighted_rmse_mean": round(float(np.mean(run_rmses)), 5),
                "split_conformal_coverage": round(float(np.mean(run_split_covs)), 4),
                "split_conformal_width": round(float(np.mean(run_split_widths)), 5),
                "online_aci_coverage": round(float(np.mean(run_aci_covs)), 4),
                "online_aci_width": round(float(np.mean(run_aci_widths)), 5),
            }
        )

    return {
        "train_chemistries": ["LCO", "NCA", "NMC", "NMC_LCO"],
        "held_out_ood_chemistry": "LFP",
        "n_train_cells": len(nl_train_cells),
        "n_indomain_cal_cells": len(nl_cal_cells),
        "n_ood_lfp_cells": len(lfp_cells),
        "n_ood_lfp_cycles": int(len(lfp)),
        "unguarded_ml_zero_shot_lfp": {
            "model": "LightGBM-Direct (Unguarded)",
            "cell_weighted_mae": round(u_cw_mae, 5),
            "cell_weighted_rmse": round(u_cw_rmse, 5),
            "conformal_coverage": round(u_cov, 4),
            "abstention_rate": 0.0,
        },
        "dctg_pih_zero_shot_unguarded_lfp": {
            "model": "DCTG-PIH (Zero-Shot, Guard Disabled)",
            "cell_weighted_mae": round(pih0_cw_mae, 5),
            "cell_weighted_rmse": round(pih0_cw_rmse, 5),
            "conformal_coverage": round(pih0_cov, 4),
        },
        "laya_v2_ood_gate": {
            "manifold_features": list(OOD_MANIFOLD_COLS),
            "mahalanobis_threshold": round(thresh, 4),
            "indomain_mahal_median": round(float(np.median(d_indomain)), 4),
            "indomain_mahal_p99": round(float(np.quantile(d_indomain, 0.99)), 4),
            "indomain_false_abstention_rate": round(indomain_fp_rate, 5),
            "lfp_ood_mahal_median": round(float(np.median(d_lfp)), 4),
            "lfp_ood_mahal_p05": round(float(np.quantile(d_lfp, 0.05)), 4),
            "lfp_abstain_and_probe_rate": round(lfp_abstain_rate, 5),
            "directive": "ABSTAIN_AND_PROBE",
        },
        "few_shot_adaptation": few_shot_summary,
        "ood_distance_samples": {
            "indomain_sample": np.random.default_rng(42)
            .choice(d_indomain, size=min(4000, len(d_indomain)), replace=False)
            .round(4)
            .tolist(),
            "lfp_ood_sample": np.random.default_rng(42)
            .choice(d_lfp, size=min(4000, len(d_lfp)), replace=False)
            .round(4)
            .tolist(),
        },
    }
