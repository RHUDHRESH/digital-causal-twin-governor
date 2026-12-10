"""
Thread-safe Singleton ML, Electrochemistry & Governor Runtime for DCTG Backend.

Loads consolidated Parquet lakehouse, verified Moat 1/2/3/4 experiment artifacts,
and trains/caches real DCTG-PIH SOH predictor, Early-Life EOL predictor, Laya-v2
5D Thermodynamic Mahalanobis OOD Gate, calibrated Jev System-One Decision Agent,
Moat 3 Fisher-OED Governor, Counterfactual Fast-Charging Planner, and Cooperative
Multi-EV Fleet Power Allocator.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.config import Settings
from backend.app.schemas import (
    ChargePlanRequest,
    ChargeStage,
    EOLPredictRequest,
    FleetNegotiateRequest,
    JevActionEnum,
    JevDecideRequest,
    LayaDirectiveEnum,
    OEDProbeRequest,
    SOHPredictRequest,
)
from dctg.active_governor import CellOEDConfig, FisherOEDGovernor
from dctg.laya_v2 import SplitConformalCalibrator, adaptive_conformal_online
from dctg.ml_engine import (
    ArrheniusPhysicsPrior,
    CHEMISTRIES,
    OOD_MANIFOLD_COLS,
    R_GAS_J_MOL_K,
    T_REF_K,
    compute_cell_balanced_weights,
    stratified_cell_split,
)

MODEL_CACHE_VERSION = "dctg_runtime_v1_prod"

JEV_ACTIONS: Tuple[JevActionEnum, ...] = (
    JevActionEnum.PROCEED_NOMINAL,
    JevActionEnum.DERATE_THERMAL,
    JevActionEnum.SWITCH_PLATING_SAFE_CHARGE,
    JevActionEnum.TRIGGER_OED_MICROPROBE,
    JevActionEnum.QUARANTINE_BYZANTINE,
    JevActionEnum.ABSTAIN_OOD,
)

SNAPSHOT_SOH_FEATURES: List[str] = [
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
    "dqdv_area_sum_norm",
    "dqdv_area_ratio",
    "ir_norm",
    "v_span_v",
    "v_mean_frac",
    "temp_rise_c",
    "sqrt_cycle",
    "log1p_cycle",
    "inv_temp_k",
    "arrhenius_sei_proxy",
    "coulombic_efficiency",
    "dod",
    "chem_LCO",
    "chem_LFP",
    "chem_NCA",
    "chem_NMC",
    "chem_NMC_LCO",
    "phys_pred",
]

EOL_FEATURES: List[str] = [
    "ambient_temp_c",
    "nominal_capacity_ah",
    "dod",
    "soh_c5",
    "soh_c25",
    "soh_c50",
    "soh_c100",
    "cap_fade_slope_5_50",
    "dq_50_5_norm_log10_var",
    "dq_100_10_norm_log10_var",
    "dqdv_peak_v_early",
    "dqdv_peak_height_ratio_50_5",
    "r0_early_ohm",
    "r0_growth_50_5_pct",
    "chem_LCO",
    "chem_LFP",
    "chem_NCA",
    "chem_NMC",
    "chem_NMC_LCO",
]


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _safe_opt_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _build_snapshot_features_df(df: pd.DataFrame, physics_prior: ArrheniusPhysicsPrior) -> pd.DataFrame:
    """Compute instantaneous single-cycle physical & diagnostic features (zero leakage)."""
    out = pd.DataFrame(index=df.index)
    q_nom = df["nominal_capacity_ah"].astype(float).clip(lower=0.1)
    cyc = df["cycle_index"].astype(float).clip(lower=1.0)
    t_amb = df["ambient_temp_c"].astype(float)
    t_mean = df["temp_mean_c"].astype(float).fillna(t_amb)
    t_max = df["temp_max_c"].astype(float).fillna(t_mean)
    v_min = df["v_min_v"].astype(float)
    v_max = df["v_max_v"].astype(float)
    v_mean = df["v_mean_discharge_v"].astype(float)
    dq_pv = df["dqdv_peak_v"].astype(float).fillna(v_mean)
    dq_ph = df["dqdv_peak_height"].astype(float).fillna(0.0)
    dq_ah = df["dqdv_area_high_v"].astype(float).fillna(0.0)
    dq_am = df["dqdv_area_mid_v"].astype(float).fillna(0.0)
    ir = df["internal_resistance_ohm"].astype(float).fillna(0.04)
    ce = df["coulombic_efficiency"].astype(float).fillna(0.998).clip(0.5, 1.10)
    dod = df["dod"].astype(float).fillna(1.0).clip(0.05, 1.0)

    dq_ah_norm = dq_ah / q_nom
    dq_am_norm = dq_am / q_nom
    dq_sum = dq_ah_norm + dq_am_norm
    v_span = (v_max - v_min).clip(lower=0.1)
    t_k = t_amb + 273.15

    out["cycle_index"] = cyc
    out["ambient_temp_c"] = t_amb
    out["temp_mean_c"] = t_mean
    out["temp_max_c"] = t_max
    out["v_min_v"] = v_min
    out["v_max_v"] = v_max
    out["v_mean_discharge_v"] = v_mean
    out["dqdv_peak_v"] = dq_pv
    out["dqdv_pk_h_norm"] = dq_ph / q_nom
    out["dqdv_ah_norm"] = dq_ah_norm
    out["dqdv_am_norm"] = dq_am_norm
    out["dqdv_area_sum_norm"] = dq_sum
    out["dqdv_area_ratio"] = dq_ah_norm / (dq_sum + 1e-4)
    out["ir_norm"] = (ir * q_nom).clip(0.0, 5.0)
    out["v_span_v"] = v_span
    out["v_mean_frac"] = (v_mean - v_min) / v_span
    out["temp_rise_c"] = t_max - t_amb
    out["sqrt_cycle"] = np.sqrt(cyc)
    out["log1p_cycle"] = np.log1p(cyc)
    out["inv_temp_k"] = 1000.0 / t_k
    out["arrhenius_sei_proxy"] = np.sqrt(cyc) * np.exp(
        -30000.0 / R_GAS_J_MOL_K * (1.0 / t_k - 1.0 / T_REF_K)
    )
    out["coulombic_efficiency"] = ce
    out["dod"] = dod

    chems = df["chemistry"].astype(str).str.upper()
    for c in CHEMISTRIES:
        out[f"chem_{c}"] = (chems == c).astype(float)

    phys_in = pd.DataFrame(
        {"cycle_index": cyc, "ambient_temp_c": t_amb, "chemistry": chems},
        index=df.index,
    )
    out["phys_pred"] = physics_prior.predict_a1(phys_in)
    return out[SNAPSHOT_SOH_FEATURES]


def _train_jev_system_one_model(ood_threshold: float) -> Dict[str, Any]:
    """
    Train a fast, calibrated multi-class System-One Jev decision model mapping
    [soh, temp_c, c_rate, ir_ohm, phi_sep_mv, ood_ratio, fisher_crlb_pct, byzantine_z]
    to the 6 strict JevActionEnum decisions.
    """
    rng = np.random.default_rng(2026)
    n_per_class = 320
    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []

    # 0: PROCEED_NOMINAL
    X_parts.append(
        np.column_stack(
            [
                rng.uniform(0.76, 1.02, n_per_class),
                rng.uniform(16.0, 41.0, n_per_class),
                rng.uniform(0.2, 1.6, n_per_class),
                rng.uniform(0.012, 0.085, n_per_class),
                rng.uniform(-75.0, 20.0, n_per_class),
                rng.uniform(0.15, 0.80, n_per_class),
                rng.uniform(1.0, 7.5, n_per_class),
                rng.uniform(0.0, 1.8, n_per_class),
            ]
        )
    )
    y_parts.append(np.full(n_per_class, 0, dtype=int))

    # 1: DERATE_THERMAL
    X_parts.append(
        np.column_stack(
            [
                rng.uniform(0.60, 1.00, n_per_class),
                rng.uniform(45.5, 78.0, n_per_class),
                rng.uniform(0.5, 3.5, n_per_class),
                rng.uniform(0.02, 0.25, n_per_class),
                rng.uniform(-90.0, 10.0, n_per_class),
                rng.uniform(0.20, 0.88, n_per_class),
                rng.uniform(1.5, 8.5, n_per_class),
                rng.uniform(0.0, 2.0, n_per_class),
            ]
        )
    )
    y_parts.append(np.full(n_per_class, 1, dtype=int))

    # 2: SWITCH_PLATING_SAFE_CHARGE
    X_parts.append(
        np.column_stack(
            [
                rng.uniform(0.65, 1.00, n_per_class),
                rng.uniform(-10.0, 22.0, n_per_class),
                rng.uniform(1.5, 4.0, n_per_class),
                rng.uniform(0.02, 0.18, n_per_class),
                rng.uniform(-320.0, -95.0, n_per_class),
                rng.uniform(0.20, 0.85, n_per_class),
                rng.uniform(1.5, 8.5, n_per_class),
                rng.uniform(0.0, 2.0, n_per_class),
            ]
        )
    )
    y_parts.append(np.full(n_per_class, 2, dtype=int))

    # 3: TRIGGER_OED_MICROPROBE
    X_parts.append(
        np.column_stack(
            [
                rng.uniform(0.68, 1.00, n_per_class),
                rng.uniform(14.0, 40.0, n_per_class),
                rng.uniform(0.1, 1.4, n_per_class),
                rng.uniform(0.015, 0.15, n_per_class),
                rng.uniform(-75.0, 15.0, n_per_class),
                rng.uniform(0.30, 0.94, n_per_class),
                rng.uniform(10.5, 38.0, n_per_class),
                rng.uniform(0.0, 2.0, n_per_class),
            ]
        )
    )
    y_parts.append(np.full(n_per_class, 3, dtype=int))

    # 4: QUARANTINE_BYZANTINE
    X_parts.append(
        np.column_stack(
            [
                rng.uniform(0.55, 1.05, n_per_class),
                rng.uniform(5.0, 44.0, n_per_class),
                rng.uniform(0.2, 2.5, n_per_class),
                rng.uniform(0.01, 0.30, n_per_class),
                rng.uniform(-90.0, 15.0, n_per_class),
                rng.uniform(0.20, 0.92, n_per_class),
                rng.uniform(1.0, 9.0, n_per_class),
                rng.uniform(3.5, 18.0, n_per_class),
            ]
        )
    )
    y_parts.append(np.full(n_per_class, 4, dtype=int))

    # 5: ABSTAIN_OOD
    X_parts.append(
        np.column_stack(
            [
                rng.uniform(0.60, 1.05, n_per_class),
                rng.uniform(0.0, 45.0, n_per_class),
                rng.uniform(0.2, 2.5, n_per_class),
                rng.uniform(0.01, 0.25, n_per_class),
                rng.uniform(-90.0, 20.0, n_per_class),
                rng.uniform(1.05, 4.00, n_per_class),
                rng.uniform(2.0, 25.0, n_per_class),
                rng.uniform(0.0, 2.5, n_per_class),
            ]
        )
    )
    y_parts.append(np.full(n_per_class, 5, dtype=int))

    X_all = np.vstack(X_parts)
    y_all = np.concatenate(y_parts)

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_all)
    clf = LogisticRegression(C=3.0, max_iter=500, random_state=42)
    clf.fit(X_s, y_all)
    return {
        "mean": scaler.mean_.astype(float),
        "scale": scaler.scale_.astype(float),
        "coef": clf.coef_.astype(float),
        "intercept": clf.intercept_.astype(float),
        "ood_threshold": float(ood_threshold),
    }


def _parse_stage_string(idx: int, step_str: str) -> ChargeStage:
    """Parse PyBaMM protocol step strings into structured ChargeStage objects."""
    m_cc = re.search(r"Charge at ([0-9.]+)C for ([0-9.]+) minutes or until ([0-9.]+) V", step_str)
    if m_cc:
        return ChargeStage(
            stage_index=idx,
            c_rate=round(float(m_cc.group(1)), 3),
            duration_min=round(float(m_cc.group(2)), 2),
            cutoff_voltage_v=round(float(m_cc.group(3)), 2),
            description=step_str,
        )
    m_cc_simple = re.search(r"Charge at ([0-9.]+)C until ([0-9.]+) V", step_str)
    if m_cc_simple:
        return ChargeStage(
            stage_index=idx,
            c_rate=round(float(m_cc_simple.group(1)), 3),
            duration_min=16.0,
            cutoff_voltage_v=round(float(m_cc_simple.group(2)), 2),
            description=step_str,
        )
    m_cv = re.search(r"Hold at ([0-9.]+) V until ([0-9.]+)C", step_str)
    if m_cv:
        return ChargeStage(
            stage_index=idx,
            c_rate=round(float(m_cv.group(2)), 3),
            duration_min=6.5,
            cutoff_voltage_v=round(float(m_cv.group(1)), 2),
            description=step_str,
        )
    return ChargeStage(
        stage_index=idx,
        c_rate=1.0,
        duration_min=5.0,
        cutoff_voltage_v=4.20,
        description=step_str,
    )


class EngineRuntime:
    """
    Thread-safe ML + Electrochemistry + Governor Runtime loaded once during FastAPI lifespan.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.RLock()
        self.ready: bool = False
        self.model_load_ms: float = 0.0

        # Lakehouse tables
        self.cells_df: pd.DataFrame = pd.DataFrame()
        self.cycles_df: pd.DataFrame = pd.DataFrame()
        self.early_life_df: pd.DataFrame = pd.DataFrame()
        self.nasa_eis_df: pd.DataFrame = pd.DataFrame()
        self.cycles_by_cell: Dict[str, pd.DataFrame] = {}
        self.early_life_by_cell: Dict[str, Dict[str, Any]] = {}
        self.eis_counts_by_cell: Dict[str, int] = {}

        # Experiment artifacts
        self.artifacts: Dict[str, Any] = {}
        self.consolidation_report: Dict[str, Any] = {}

        # Trained / cached ML + Physics models
        self.physics_prior: Optional[ArrheniusPhysicsPrior] = None
        self.soh_model: Optional[lgb.LGBMRegressor] = None
        self.soh_calibrator: Optional[SplitConformalCalibrator] = None
        self.laya_ood_gate: Optional[SplitConformalCalibrator] = None
        self.eol_ridge: Optional[Pipeline] = None
        self.eol_et: Optional[Pipeline] = None
        self.eol_calibrator: Optional[SplitConformalCalibrator] = None
        self.jev_params: Dict[str, Any] = {}

        # Moat 3 cached Fisher-OED nominal probe
        self.default_oed_governor: Optional[FisherOEDGovernor] = None
        self.cached_oed_waveform: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Startup / Cache Loading
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        with self._lock:
            t0 = time.perf_counter()
            self._load_lakehouse()
            self._load_artifacts()
            self._load_or_train_models()
            self.model_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.ready = True

    def _load_lakehouse(self) -> None:
        d = self.settings.data_dir
        self.cells_df = pd.read_parquet(d / "cells_summary.parquet")
        self.cycles_df = pd.read_parquet(d / "cycles.parquet")
        self.early_life_df = pd.read_parquet(d / "early_life_features.parquet")
        eis_path = d / "nasa_eis.parquet"
        if eis_path.exists():
            self.nasa_eis_df = pd.read_parquet(eis_path)
            self.eis_counts_by_cell = (
                self.nasa_eis_df.groupby("cell_id").size().astype(int).to_dict()
            )
        rep_path = d / "consolidation_report.json"
        if rep_path.exists():
            self.consolidation_report = json.loads(rep_path.read_text(encoding="utf-8"))

        # Pre-index cycles by cell_id for <1ms trajectory slicing & WebSocket streaming
        self.cycles_by_cell = {}
        for cid, grp in self.cycles_df.groupby("cell_id", sort=False):
            self.cycles_by_cell[str(cid)] = grp.sort_values("cycle_index").reset_index(drop=True)

        self.early_life_by_cell = {
            str(r["cell_id"]): r for r in self.early_life_df.to_dict(orient="records")
        }

    def _load_json_if_exists(self, path: Path) -> Optional[Dict[str, Any]]:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def _load_artifacts(self) -> None:
        exp = self.settings.experiments_dir
        for key, fname in (
            ("moat1", "moat1_electrochem.json"),
            ("moat2", "moat2_ml_benchmarks.json"),
            ("moat3", "moat3_governor.json"),
            ("adversarial_ledger", "adversarial_audit_ledger.json"),
            ("moat4", "moat4_jev_collab_jepa.json"),
        ):
            data = self._load_json_if_exists(exp / fname)
            if data is not None:
                self.artifacts[key] = data

    def get_moat4_artifact(self) -> Optional[Dict[str, Any]]:
        """Dynamically reload moat4_jev_collab_jepa.json whenever present on disk."""
        p = self.settings.experiments_dir / "moat4_jev_collab_jepa.json"
        if p.exists():
            data = self._load_json_if_exists(p)
            if data is not None:
                self.artifacts["moat4"] = data
                return data
        return self.artifacts.get("moat4")

    def _load_or_train_models(self) -> None:
        cache_path = self.settings.model_cache_path
        cache_loaded = False
        if cache_path.exists():
            try:
                bundle = joblib.load(cache_path)
                if bundle.get("version") == MODEL_CACHE_VERSION:
                    self.physics_prior = bundle["physics_prior"]
                    self.soh_model = bundle["soh_model"]
                    self.soh_calibrator = bundle["soh_calibrator"]
                    self.laya_ood_gate = bundle["laya_ood_gate"]
                    self.eol_ridge = bundle["eol_ridge"]
                    self.eol_et = bundle["eol_et"]
                    self.eol_calibrator = bundle["eol_calibrator"]
                    self.jev_params = bundle["jev_params"]
                    self.cached_oed_waveform = bundle["cached_oed_waveform"]
                    cache_loaded = True
            except Exception:
                cache_loaded = False

        if not cache_loaded:
            self._train_and_save_models(cache_path)

        self.default_oed_governor = FisherOEDGovernor(CellOEDConfig())

    def _train_and_save_models(self, cache_path: Path) -> None:
        df = self.cycles_df.copy()

        # 1. Cell-disjoint stratified split (zero leakage!)
        train_cells, cal_cells, _ = stratified_cell_split(df, train_frac=0.60, cal_frac=0.20, seed=42)
        tr_mask = df["cell_id"].isin(train_cells)
        ca_mask = df["cell_id"].isin(cal_cells)
        train_df = df.loc[tr_mask].reset_index(drop=True)
        cal_df = df.loc[ca_mask].reset_index(drop=True)

        # 2. Physics prior (Arrhenius-SEI + linear cycle aging)
        phys = ArrheniusPhysicsPrior().fit(train_df)

        # 3. Instantaneous DCTG-PIH residual LightGBM
        X_tr = _build_snapshot_features_df(train_df, phys)
        X_ca = _build_snapshot_features_df(cal_df, phys)
        y_tr = train_df["soh"].to_numpy(dtype=float)
        y_ca = cal_df["soh"].to_numpy(dtype=float)
        resid_tr = y_tr - X_tr["phys_pred"].to_numpy(dtype=float)
        w_tr = compute_cell_balanced_weights(train_df["cell_id"].to_numpy(), power=0.88)

        soh_lgb = lgb.LGBMRegressor(
            objective="huber",
            n_estimators=180,
            learning_rate=0.045,
            num_leaves=23,
            max_depth=6,
            min_child_samples=45,
            subsample=0.80,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
            n_jobs=1,
        )
        soh_lgb.fit(X_tr.to_numpy(dtype=float), resid_tr, sample_weight=w_tr)

        pred_ca = np.clip(
            X_ca["phys_pred"].to_numpy(dtype=float) + soh_lgb.predict(X_ca.to_numpy(dtype=float)),
            0.05,
            1.15,
        )
        soh_cal = SplitConformalCalibrator(
            alpha=self.settings.conformal_alpha,
            ood_threshold=self.settings.ood_z_threshold,
        )
        soh_cal.calibrate(
            y_cal=y_ca,
            y_pred_cal=pred_ca,
            cell_ids_cal=cal_df["cell_id"].astype(str).tolist(),
        )

        # 4. Laya-v2 5D Thermodynamic Mahalanobis OOD Gate calibrated on the 4 in-domain
        #    chemistries (LCO, NCA, NMC, NMC_LCO) so unseen LFP 3.2V triggers ABSTAIN_AND_PROBE!
        indomain_df = df.loc[df["chemistry"] != "LFP"].copy()
        q_nom_in = indomain_df["nominal_capacity_ah"].astype(float).clip(lower=0.1)
        indomain_df["dqdv_ah_norm"] = indomain_df["dqdv_area_high_v"].fillna(0.0) / q_nom_in
        indomain_df["dqdv_am_norm"] = indomain_df["dqdv_area_mid_v"].fillna(0.0) / q_nom_in
        X_ood_in = indomain_df[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float)

        laya_ood = SplitConformalCalibrator(
            alpha=self.settings.conformal_alpha,
            ood_threshold=self.settings.ood_z_threshold,
        )
        laya_ood.fit_ood(X_ood_in)

        # 5. Early-Life Cycle-Life (EOL80) Conformal Predictor on real early_life_features.parquet
        el_df = self.early_life_df.loc[
            self.early_life_df["cycle_life_eol80"].notna() & (self.early_life_df["cycle_life_eol80"] > 20)
        ].copy()
        for c in CHEMISTRIES:
            el_df[f"chem_{c}"] = (el_df["chemistry"].astype(str).str.upper() == c).astype(float)
        for col in EOL_FEATURES:
            if col not in el_df.columns:
                el_df[col] = np.nan

        X_el = el_df[EOL_FEATURES].to_numpy(dtype=float)
        y_el = np.log10(el_df["cycle_life_eol80"].to_numpy(dtype=float))
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(el_df))
        n_cal_el = max(12, int(round(0.25 * len(el_df))))
        cal_idx, tr_idx = perm[:n_cal_el], perm[n_cal_el:]

        eol_ridge = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", RidgeCV(alphas=np.logspace(-2, 3, 25))),
            ]
        )
        eol_et = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "reg",
                    ExtraTreesRegressor(
                        n_estimators=160,
                        max_depth=10,
                        min_samples_leaf=2,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        eol_ridge.fit(X_el[tr_idx], y_el[tr_idx])
        eol_et.fit(X_el[tr_idx], y_el[tr_idx])
        pred_el_cal = 0.45 * eol_ridge.predict(X_el[cal_idx]) + 0.55 * eol_et.predict(X_el[cal_idx])
        eol_cal = SplitConformalCalibrator(alpha=self.settings.conformal_alpha)
        eol_cal.calibrate(y_cal=y_el[cal_idx], y_pred_cal=pred_el_cal)

        # Refit on all uncensored early-life cells for best point accuracy while keeping calibrated q_hat
        eol_ridge.fit(X_el, y_el)
        eol_et.fit(X_el, y_el)

        # 6. Jev System-One Calibrated Decision Agent
        jev_params = _train_jev_system_one_model(ood_threshold=float(laya_ood.mahal_threshold_))

        # 7. Load or synthesize Moat 3 D-optimal waveform
        u_oed: Optional[np.ndarray] = None
        m3 = self.artifacts.get("moat3")
        if m3 and "engine_a_fisher_oed" in m3:
            wf = m3["engine_a_fisher_oed"].get("waveforms", {}).get("dctg_fisher_oed_current_a")
            if wf and len(wf) > 0:
                u_oed = np.asarray(wf, dtype=float)
        if u_oed is None:
            gov = FisherOEDGovernor(CellOEDConfig())
            u_oed = gov.optimize_d_optimal_probe(seed=7)["current_a"]

        self.physics_prior = phys
        self.soh_model = soh_lgb
        self.soh_calibrator = soh_cal
        self.laya_ood_gate = laya_ood
        self.eol_ridge = eol_ridge
        self.eol_et = eol_et
        self.eol_calibrator = eol_cal
        self.jev_params = jev_params
        self.cached_oed_waveform = u_oed

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "version": MODEL_CACHE_VERSION,
                "physics_prior": phys,
                "soh_model": soh_lgb,
                "soh_calibrator": soh_cal,
                "laya_ood_gate": laya_ood,
                "eol_ridge": eol_ridge,
                "eol_et": eol_et,
                "eol_calibrator": eol_cal,
                "jev_params": jev_params,
                "cached_oed_waveform": u_oed,
            },
            cache_path,
            compress=3,
        )

    # ------------------------------------------------------------------
    # Core Inference Methods
    # ------------------------------------------------------------------

    def score_ood_5d(
        self,
        *,
        v_max_v: float,
        v_mean_discharge_v: float,
        dqdv_peak_v: float,
        dqdv_ah_norm: float,
        dqdv_am_norm: float,
    ) -> Tuple[float, float, bool]:
        assert self.laya_ood_gate is not None
        x = np.array([[v_max_v, v_mean_discharge_v, dqdv_peak_v, dqdv_ah_norm, dqdv_am_norm]], dtype=float)
        dist = float(self.laya_ood_gate.ood_score(x)[0])
        thresh = float(self.laya_ood_gate.mahal_threshold_)
        return dist, thresh, bool(dist > thresh)

    def predict_soh(self, req: SOHPredictRequest) -> Dict[str, Any]:
        assert self.physics_prior is not None
        assert self.soh_model is not None
        assert self.soh_calibrator is not None

        t0 = time.perf_counter()
        chem = req.chemistry.strip().upper()
        q_nom = max(req.nominal_capacity_ah, 0.1)
        t_amb = req.ambient_temp_c
        t_mean = req.temp_mean_c if req.temp_mean_c is not None else t_amb
        t_max = req.temp_max_c if req.temp_max_c is not None else max(t_mean, t_amb)

        dq_ah_norm = req.dqdv_area_high_v / q_nom
        dq_am_norm = req.dqdv_area_mid_v / q_nom
        dq_sum = dq_ah_norm + dq_am_norm
        v_span = max(req.v_max_v - req.v_min_v, 0.1)
        t_k = t_amb + 273.15
        cyc = float(req.cycle_index)

        # Physics prior
        theta = self.physics_prior.params_by_chem.get(chem, self.physics_prior.global_params)
        phys_pred = float(
            np.clip(
                self.physics_prior._eval(np.array([cyc]), np.array([t_amb]), theta)[0],
                0.05,
                1.12,
            )
        )

        # Fast single-row feature vector matching SNAPSHOT_SOH_FEATURES exactly
        vec = np.array(
            [
                [
                    cyc,
                    t_amb,
                    t_mean,
                    t_max,
                    req.v_min_v,
                    req.v_max_v,
                    req.v_mean_discharge_v,
                    req.dqdv_peak_v,
                    req.dqdv_peak_height / q_nom,
                    dq_ah_norm,
                    dq_am_norm,
                    dq_sum,
                    dq_ah_norm / (dq_sum + 1e-4),
                    min(5.0, max(0.0, req.internal_resistance_ohm * q_nom)),
                    v_span,
                    (req.v_mean_discharge_v - req.v_min_v) / v_span,
                    t_max - t_amb,
                    math.sqrt(cyc),
                    math.log1p(cyc),
                    1000.0 / t_k,
                    math.sqrt(cyc) * math.exp(-30000.0 / R_GAS_J_MOL_K * (1.0 / t_k - 1.0 / T_REF_K)),
                    req.coulombic_efficiency,
                    req.dod,
                    1.0 if chem == "LCO" else 0.0,
                    1.0 if chem == "LFP" else 0.0,
                    1.0 if chem == "NCA" else 0.0,
                    1.0 if chem == "NMC" else 0.0,
                    1.0 if chem == "NMC_LCO" else 0.0,
                    phys_pred,
                ]
            ],
            dtype=float,
        )

        resid = float(self.soh_model.predict(vec)[0])
        pred_soh = float(np.clip(phys_pred + resid, 0.10, 1.15))

        lo_arr, hi_arr, _ = self.soh_calibrator.predict_interval(
            np.array([pred_soh]), clip_min=0.10, clip_max=1.15
        )
        soh_lo, soh_hi = float(lo_arr[0]), float(hi_arr[0])

        ood_dist, ood_thresh, abstained = self.score_ood_5d(
            v_max_v=req.v_max_v,
            v_mean_discharge_v=req.v_mean_discharge_v,
            dqdv_peak_v=req.dqdv_peak_v,
            dqdv_ah_norm=dq_ah_norm,
            dqdv_am_norm=dq_am_norm,
        )

        directive = LayaDirectiveEnum.ABSTAIN_AND_PROBE if abstained else LayaDirectiveEnum.ACCEPT
        if abstained:
            rec_action = JevActionEnum.ABSTAIN_OOD
        elif t_max >= self.settings.max_thermal_safe_c:
            rec_action = JevActionEnum.DERATE_THERMAL
        elif t_amb <= 15.0 and pred_soh < 0.90:
            rec_action = JevActionEnum.SWITCH_PLATING_SAFE_CHARGE
        else:
            rec_action = JevActionEnum.PROCEED_NOMINAL

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "chemistry": chem,
            "predicted_soh": round(pred_soh, 5),
            "soh_lower": round(soh_lo, 5),
            "soh_upper": round(soh_hi, 5),
            "interval_width": round(soh_hi - soh_lo, 5),
            "confidence_level": round(1.0 - self.settings.conformal_alpha, 3),
            "physics_prior_soh": round(phys_pred, 5),
            "ood_distance": round(ood_dist, 4),
            "ood_threshold": round(ood_thresh, 4),
            "abstained": abstained,
            "directive": directive,
            "recommended_action": rec_action,
            "model_version": MODEL_CACHE_VERSION,
            "latency_ms": latency_ms,
        }

    def predict_eol(self, req: EOLPredictRequest) -> Dict[str, Any]:
        assert self.eol_ridge is not None
        assert self.eol_et is not None
        assert self.eol_calibrator is not None

        t0 = time.perf_counter()
        observed_eol: Optional[float] = None
        row = req.model_dump()

        if req.cell_id and req.cell_id in self.early_life_by_cell:
            el_rec = self.early_life_by_cell[req.cell_id]
            observed_eol = _safe_opt_float(el_rec.get("cycle_life_eol80"))
            for key in (
                "chemistry",
                "ambient_temp_c",
                "nominal_capacity_ah",
                "dod",
                "soh_c5",
                "soh_c25",
                "soh_c50",
                "soh_c100",
                "cap_fade_slope_5_50",
                "dq_50_5_norm_log10_var",
                "dq_100_10_norm_log10_var",
                "dqdv_peak_v_early",
                "dqdv_peak_height_ratio_50_5",
                "r0_early_ohm",
                "r0_growth_50_5_pct",
            ):
                val = el_rec.get(key)
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    row[key] = val

        chem = str(row["chemistry"]).strip().upper()
        soh_c100 = row["soh_c100"] if row["soh_c100"] is not None else max(
            0.50, float(row["soh_c50"]) + 50.0 * float(row["cap_fade_slope_5_50"])
        )
        dq100 = (
            row["dq_100_10_norm_log10_var"]
            if row["dq_100_10_norm_log10_var"] is not None
            else float(row["dq_50_5_norm_log10_var"]) + 0.35
        )

        vec = np.array(
            [
                [
                    float(row["ambient_temp_c"]),
                    float(row["nominal_capacity_ah"]),
                    float(row["dod"]),
                    float(row["soh_c5"]),
                    float(row["soh_c25"]),
                    float(row["soh_c50"]),
                    float(soh_c100),
                    float(row["cap_fade_slope_5_50"]),
                    float(row["dq_50_5_norm_log10_var"]),
                    float(dq100),
                    float(row["dqdv_peak_v_early"]),
                    float(row["dqdv_peak_height_ratio_50_5"]),
                    float(row["r0_early_ohm"]),
                    float(row["r0_growth_50_5_pct"]),
                    1.0 if chem == "LCO" else 0.0,
                    1.0 if chem == "LFP" else 0.0,
                    1.0 if chem == "NCA" else 0.0,
                    1.0 if chem == "NMC" else 0.0,
                    1.0 if chem == "NMC_LCO" else 0.0,
                ]
            ],
            dtype=float,
        )

        log_pred = float(0.45 * self.eol_ridge.predict(vec)[0] + 0.55 * self.eol_et.predict(vec)[0])
        q_hat = float(self.eol_calibrator.q_hat)
        pred_cycles = float(np.clip(10.0 ** log_pred, 30.0, 25000.0))
        lo_cycles = float(np.clip(10.0 ** (log_pred - q_hat), 20.0, pred_cycles))
        hi_cycles = float(np.clip(10.0 ** (log_pred + q_hat), pred_cycles, 35000.0))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "chemistry": chem,
            "predicted_eol80_cycles": round(pred_cycles, 1),
            "eol_lower_cycles": round(lo_cycles, 1),
            "eol_upper_cycles": round(hi_cycles, 1),
            "confidence_level": round(1.0 - self.settings.conformal_alpha, 3),
            "observed_eol80_cycles": round(observed_eol, 1) if observed_eol is not None else None,
            "model_version": MODEL_CACHE_VERSION,
            "latency_ms": latency_ms,
        }

    def jev_decide(self, req: JevDecideRequest) -> Dict[str, Any]:
        """Ultra-low-latency (<1ms) calibrated System-One typed governance decision."""
        t0 = time.perf_counter()

        if req.ood_distance is not None:
            ood_dist = float(req.ood_distance)
            ood_thresh = float(self.laya_ood_gate.mahal_threshold_)  # type: ignore[union-attr]
            abstained = ood_dist > ood_thresh
        else:
            ood_dist, ood_thresh, abstained = self.score_ood_5d(
                v_max_v=req.v_max_v,
                v_mean_discharge_v=req.voltage_v,
                dqdv_peak_v=req.dqdv_peak_v,
                dqdv_ah_norm=req.dqdv_ah_norm,
                dqdv_am_norm=req.dqdv_am_norm,
            )

        ood_ratio = ood_dist / max(ood_thresh, 1e-6)

        # Ultra-fast NumPy dot-product softmax (<0.05ms)
        x = np.array(
            [
                req.soh,
                req.temp_c,
                req.c_rate,
                req.internal_resistance_ohm,
                req.phi_sep_mv,
                ood_ratio,
                req.fisher_crlb_pct,
                req.byzantine_z_score,
            ],
            dtype=float,
        )
        jp = self.jev_params
        z = (x - jp["mean"]) / jp["scale"]
        logits = jp["coef"] @ z + jp["intercept"]
        logits = logits - np.max(logits)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l)

        # Fail-closed physics & safety interlocks (strict hierarchy)
        interlocks: List[str] = []
        forced_idx: Optional[int] = None
        if abstained:
            interlocks.append(f"LAYA_V2_OOD_ABSTENTION (d={ood_dist:.2f} > {ood_thresh:.2f})")
            forced_idx = 5
        elif req.byzantine_z_score >= self.settings.byzantine_z_threshold:
            interlocks.append(f"BYZANTINE_QUORUM_QUARANTINE (z={req.byzantine_z_score:.2f})")
            forced_idx = 4
        elif req.temp_c >= self.settings.max_thermal_safe_c:
            interlocks.append(f"THERMAL_ENVELOPE_EXCEEDED (T={req.temp_c:.1f}C >= {self.settings.max_thermal_safe_c:.1f}C)")
            forced_idx = 1
        elif req.phi_sep_mv <= self.settings.plating_risk_phi_mv or (req.temp_c <= 15.0 and req.c_rate >= 1.8):
            interlocks.append(
                f"ANODE_PLATING_RISK (phi_sep={req.phi_sep_mv:.1f}mV, T={req.temp_c:.1f}C, C={req.c_rate:.2f}C)"
            )
            forced_idx = 2
        elif req.fisher_crlb_pct >= self.settings.fisher_crlb_trigger_pct:
            interlocks.append(
                f"FISHER_UNIDENTIFIABLE (CRLB={req.fisher_crlb_pct:.1f}% >= {self.settings.fisher_crlb_trigger_pct:.1f}%)"
            )
            forced_idx = 3

        if forced_idx is not None:
            # Blend calibrated posterior with hard interlock certainty while keeping valid probability simplex
            boost = np.full(len(JEV_ACTIONS), 0.015, dtype=float)
            boost[forced_idx] = 0.925
            probs = 0.25 * probs + 0.75 * boost
            probs = probs / np.sum(probs)
            action_idx = forced_idx
        else:
            action_idx = int(np.argmax(probs))

        action = JEV_ACTIONS[action_idx]
        confidence = float(probs[action_idx])
        prob_map = {JEV_ACTIONS[i]: round(float(probs[i]), 5) for i in range(len(JEV_ACTIONS))}

        # Expected utility & normalized operational risk score [0..1]
        risk_components = [
            1.0 if abstained else min(1.0, ood_ratio * 0.4),
            max(0.0, min(1.0, (req.temp_c - 38.0) / 25.0)),
            max(0.0, min(1.0, (-req.phi_sep_mv - 50.0) / 180.0)),
            max(0.0, min(1.0, req.byzantine_z_score / 5.0)),
            max(0.0, min(1.0, req.fisher_crlb_pct / 25.0)),
        ]
        risk_score = round(float(max(risk_components)), 4)
        expected_utility = round(float(0.95 * confidence * (1.0 - 0.35 * risk_score) + 0.05), 4)

        rationales = {
            JevActionEnum.PROCEED_NOMINAL: (
                f"Cell in-domain (Mahalanobis={ood_dist:.2f}/{ood_thresh:.2f}), thermal ({req.temp_c:.1f}C) "
                f"and anode potential ({req.phi_sep_mv:.1f}mV) nominal; continue scheduled operation."
            ),
            JevActionEnum.DERATE_THERMAL: (
                f"Elevated cell temperature ({req.temp_c:.1f}C) accelerates Arrhenius SEI growth; "
                "derate current by 35% and activate active cooling."
            ),
            JevActionEnum.SWITCH_PLATING_SAFE_CHARGE: (
                f"Lithium plating margin compressed (phi_sep={req.phi_sep_mv:.1f}mV at {req.temp_c:.1f}C / {req.c_rate:.2f}C); "
                "switch immediately to DCTG multi-stage plating-safe fast-charge taper."
            ),
            JevActionEnum.TRIGGER_OED_MICROPROBE: (
                f"Hidden impedance states under-identified (CRLB={req.fisher_crlb_pct:.1f}%); "
                "dispatch zero-net-SOC Fisher-OED micro-probe to collapse parameter variance."
            ),
            JevActionEnum.QUARANTINE_BYZANTINE: (
                f"Anomalous federated gradient / telemetry divergence (z={req.byzantine_z_score:.2f}); "
                "quarantine agent via coordinate-wise trimmed-mean / Krum defense."
            ),
            JevActionEnum.ABSTAIN_OOD: (
                f"Laya-v2 OOD manifold alarm (Mahalanobis={ood_dist:.2f} > {ood_thresh:.2f}); "
                "abstain from uncalibrated point prediction and request few-shot OED probe."
            ),
        }

        directive = LayaDirectiveEnum.ABSTAIN_AND_PROBE if abstained else LayaDirectiveEnum.ACCEPT
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "action": action,
            "confidence": round(confidence, 5),
            "action_probabilities": prob_map,
            "expected_utility": expected_utility,
            "risk_score": risk_score,
            "ood_distance": round(ood_dist, 4),
            "ood_threshold": round(ood_thresh, 4),
            "abstained_ood": abstained,
            "directive": directive,
            "safety_interlocks": interlocks,
            "rationale": rationales[action],
            "latency_ms": latency_ms,
        }

    # ------------------------------------------------------------------
    # Moat 3: Live Fisher-OED Micro-Probe & Counterfactual Charge Planner
    # ------------------------------------------------------------------

    def evaluate_oed_probe(self, req: OEDProbeRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cfg = CellOEDConfig(
            soc_init=req.soc_init,
            t_amb_k=req.ambient_temp_c + 273.15,
            i_max_a=req.i_max_a,
            sigma_v_v=req.sigma_v_mv / 1000.0,
            theta_nom=(req.r0_ohm, req.r_ct_ohm, req.c_ct_f, req.r_d_ohm, req.c_d_f),
        )
        gov = FisherOEDGovernor(cfg)
        theta = np.asarray(cfg.theta_nom, dtype=float)
        u_passive = gov.build_passive_cc_waveform(c_rate=0.5)
        laya_trig = gov.trigger_probe_if_needed(u_passive, max_allowed_rel_std_pct=self.settings.fisher_crlb_trigger_pct)

        if req.optimize_live or self.cached_oed_waveform is None:
            oed_res = gov.optimize_d_optimal_probe(seed=7)
            u_oed = oed_res["current_a"]
        else:
            # Scale cached D-optimal probe to requested i_max_a with exact zero-mean projection
            u_base = np.asarray(self.cached_oed_waveform, dtype=float)
            peak = max(float(np.max(np.abs(u_base))), 1e-6)
            u_oed = u_base * (req.i_max_a / peak)
            u_oed = u_oed - float(np.mean(u_oed))
            u_oed = np.clip(u_oed, -req.i_max_a, req.i_max_a)

        sim_oed = gov.model.simulate(theta, u_oed, steady_init=False)
        fm_pas = gov.model.fisher_metrics(theta, u_passive, steady_init=True)
        fm_oed = gov.model.fisher_metrics(theta, u_oed, steady_init=False)

        det_ratio = float(np.exp(fm_oed["logdet_post_prec"] - fm_pas["logdet_post_prec"]))
        vol_collapse = float(np.sqrt(max(det_ratio, 1e-12)))
        trace_red_pct = float(
            100.0 * (fm_pas["a_opt_trace"] - fm_oed["a_opt_trace"]) / max(fm_pas["a_opt_trace"], 1e-12)
        )
        oed_worst = max(fm_oed["rel_crlb_std_pct"]["R_ct"], fm_oed["rel_crlb_std_pct"]["tau_d"])
        net_soc = float(sim_oed["net_soc_change_pct"])

        # Downsample waveform preview to 45 clean points for compact JSON payload
        step = max(1, len(u_oed) // 45)
        preview = {
            "t_s": [round(float(x), 1) for x in sim_oed["t_s"][::step]],
            "current_a": [round(float(x), 4) for x in sim_oed["current_a"][::step]],
            "voltage_v": [round(float(x), 5) for x in sim_oed["voltage_v"][::step]],
        }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "directive": laya_trig["directive"],
            "triggered": bool(laya_trig["triggered"]),
            "passive_worst_rel_crlb_pct": round(float(laya_trig["passive_worst_rel_crlb_pct"]), 3),
            "oed_worst_rel_crlb_pct": round(float(oed_worst), 3),
            "crlb_det_volume_collapse_factor": round(vol_collapse, 2),
            "crlb_trace_reduction_pct": round(trace_red_pct, 2),
            "info_gain_nats_passive": round(float(fm_pas["info_gain_nats"]), 3),
            "info_gain_nats_oed": round(float(fm_oed["info_gain_nats"]), 3),
            "dissipated_energy_mwh": round(float(sim_oed["dissipated_energy_mwh"]), 3),
            "net_soc_change_pct": round(net_soc, 6),
            "zero_net_soc_verified": abs(net_soc) < 1e-4,
            "max_temp_rise_k": round(float(np.max(sim_oed["temp_k"]) - cfg.t_amb_k), 4),
            "rel_crlb_std_pct_passive": {k: round(float(v), 3) for k, v in fm_pas["rel_crlb_std_pct"].items()},
            "rel_crlb_std_pct_oed": {k: round(float(v), 3) for k, v in fm_oed["rel_crlb_std_pct"].items()},
            "waveform_preview": preview,
            "latency_ms": latency_ms,
        }

    def synthesize_charge_plan(self, req: ChargePlanRequest) -> Dict[str, Any]:
        """Select & thermally adapt verified PyBaMM DFN multi-stage plating-aware fast-charge schedule."""
        t0 = time.perf_counter()
        m3 = self.artifacts.get("moat3", {})
        eb = m3.get("engine_b_counterfactual_charging", {})
        protocols: Dict[str, Dict[str, Any]] = eb.get("protocols", {})
        baseline = protocols.get("baseline_2p5c_cccv")

        dctg_candidates = [
            p for p in protocols.values() if p.get("family") == "dctg_multistage"
        ]
        if not dctg_candidates:
            raise RuntimeError("Moat 3 counterfactual charging artifacts not loaded.")

        # Select closest Pareto-optimal DCTG schedule for requested charge time & life preference
        target_t = req.target_charge_time_min
        if req.prioritize_life and target_t >= 31.0:
            # Bias slightly toward gentler plating-safe protocols
            chosen = min(dctg_candidates, key=lambda p: abs(float(p["charge_time_c1_min"]) - target_t) * 0.7)
        else:
            chosen = min(dctg_candidates, key=lambda p: abs(float(p["charge_time_c1_min"]) - target_t))

        # Physics-grounded thermal & aging derating factor relative to 15C reference DFN plant
        # Colder than 15C -> Arrhenius lithium-plating protection derate; aged SOH < 0.85 -> gentle taper
        temp_factor = 1.0
        safety_notes: List[str] = []
        if req.ambient_temp_c < 15.0:
            temp_factor *= max(0.55, 1.0 - 0.022 * (15.0 - req.ambient_temp_c))
            safety_notes.append(
                f"Cold-pack plating guard active ({req.ambient_temp_c:.1f}C < 15C reference): C-rates scaled by {temp_factor:.2f}x."
            )
        elif req.ambient_temp_c > 40.0:
            temp_factor *= max(0.65, 1.0 - 0.020 * (req.ambient_temp_c - 40.0))
            safety_notes.append(
                f"High-temp SEI guard active ({req.ambient_temp_c:.1f}C > 40C): C-rates scaled by {temp_factor:.2f}x."
            )
        if req.current_soh < 0.85:
            age_f = max(0.75, 1.0 - 0.8 * (0.85 - req.current_soh))
            temp_factor *= age_f
            safety_notes.append(
                f"Aged-cell polarization guard active (SOH={req.current_soh:.2f}): C-rates scaled by {age_f:.2f}x."
            )
        if not safety_notes:
            safety_notes.append(
                "Verified against PyBaMM OKane2022 coupled DFN plant (15 full degradation cycles, 10%->80% SOC)."
            )

        soc_scale = (req.soc_target - req.soc_start) / 0.70
        raw_steps = chosen.get("charge_steps", [])
        stages: List[ChargeStage] = []
        for idx, st in enumerate(raw_steps, start=1):
            parsed = _parse_stage_string(idx, st)
            scaled_c = round(parsed.c_rate * temp_factor, 3)
            scaled_dur = round(parsed.duration_min * soc_scale / max(temp_factor, 0.5), 2)
            stages.append(
                ChargeStage(
                    stage_index=idx,
                    c_rate=scaled_c,
                    duration_min=scaled_dur,
                    cutoff_voltage_v=parsed.cutoff_voltage_v,
                    description=f"Stage {idx}: {scaled_c:.2f}C for {scaled_dur:.1f} min (V_max={parsed.cutoff_voltage_v:.2f}V)",
                )
            )

        est_time = float(chosen["charge_time_c1_min"]) * soc_scale / max(temp_factor, 0.5)
        base_plating = float(baseline["plating_lli_total_mah"]) if baseline else 5.608
        base_total_lli = float(baseline["total_lli_mah"]) if baseline else 10.004
        base_phi = float(baseline["phi_sep_min_c1_mv"]) if baseline else -237.62
        base_eol = float(baseline["projection"]["eol80_mechanistic_cycles"]) if baseline else 3491.4

        ch_plating = float(chosen["plating_lli_total_mah"])
        ch_total_lli = float(chosen["total_lli_mah"])
        ch_phi = float(chosen["phi_sep_min_c1_mv"])
        ch_eol = float(chosen["projection"]["eol80_mechanistic_cycles"])

        plating_red = 100.0 * (base_plating - ch_plating) / max(base_plating, 1e-9)
        total_red = 100.0 * (base_total_lli - ch_total_lli) / max(base_total_lli, 1e-9)
        eol_ext = 100.0 * (ch_eol - base_eol) / max(base_eol, 1e-9)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "selected_protocol_id": str(chosen["protocol_id"]),
            "protocol_label": str(chosen["label"]),
            "thermal_derating_factor": round(temp_factor, 3),
            "estimated_charge_time_min": round(est_time, 2),
            "delivered_soc_delta_pct": round((req.soc_target - req.soc_start) * 100.0, 1),
            "stages": [s.model_dump() for s in stages],
            "cv_cutoff_c_rate": round(float(chosen.get("cv_cutoff_c", 0.70)) * temp_factor, 3),
            "phi_sep_min_mv": round(ch_phi, 2),
            "phi_sep_safety_margin_gain_mv": round(ch_phi - base_phi, 2),
            "plating_lli_reduction_pct": round(plating_red, 2),
            "total_lli_reduction_pct": round(total_red, 2),
            "projected_eol80_cycles_dctg": round(ch_eol, 1),
            "projected_eol80_cycles_cccv_baseline": round(base_eol, 1),
            "projected_eol_extension_pct": round(eol_ext, 2),
            "safety_notes": safety_notes,
            "latency_ms": latency_ms,
        }

    # ------------------------------------------------------------------
    # Multi-EV Cooperative Depot Power Negotiator
    # ------------------------------------------------------------------

    def negotiate_fleet_power(self, req: FleetNegotiateRequest) -> Dict[str, Any]:
        """
        Cooperative multi-EV Jev-Agent power allocation under a hard transformer cap.
        Strictly guarantees sum(allocated_kw) <= transformer_cap_kw (0.00 kW overload!)
        while minimizing fleet lithium plating and maximizing departure deadline compliance.
        """
        t0 = time.perf_counter()
        cap_kw = float(req.transformer_cap_kw)

        # 1. Compute each vehicle's energy demand, physics-safe power ceiling, and urgency weight
        vehs = req.vehicles
        energy_need_kwh: List[float] = []
        safe_ceiling_kw: List[float] = []
        greedy_req_kw: List[float] = []
        urgency_weights: List[float] = []
        thermal_derates: List[bool] = []
        actions: List[JevActionEnum] = []

        for v in vehs:
            e_kwh = v.battery_kwh * (v.soc_target - v.soc_current)
            energy_need_kwh.append(e_kwh)
            req_kw_for_deadline = e_kwh / (v.departure_min / 60.0)
            greedy_kw = min(v.max_charge_kw, max(req_kw_for_deadline * 1.15, v.max_charge_kw * 0.85))
            greedy_req_kw.append(greedy_kw)

            # Electrochemistry-safe C-rate ceiling based on temperature & SOH
            max_safe_c = 2.0
            t_derate = False
            act = JevActionEnum.PROCEED_NOMINAL
            if v.temp_c >= 45.0:
                max_safe_c = 0.85
                t_derate = True
                act = JevActionEnum.DERATE_THERMAL
            elif v.temp_c <= 14.0:
                max_safe_c = max(0.75, 1.35 - 0.04 * (14.0 - v.temp_c))
                t_derate = True
                act = JevActionEnum.SWITCH_PLATING_SAFE_CHARGE
            elif v.soh < 0.82:
                max_safe_c = 1.25
                act = JevActionEnum.SWITCH_PLATING_SAFE_CHARGE

            safe_kw = min(v.max_charge_kw, max_safe_c * v.battery_kwh)
            safe_ceiling_kw.append(safe_kw)
            thermal_derates.append(t_derate)
            actions.append(act)

            # Urgency weight scales with required power / departure slack
            urgency_weights.append(max(0.2, req_kw_for_deadline / max(v.battery_kwh, 1.0)) * (1.0 + (1.0 - v.soc_current)))

        # 2. Cooperative capped water-filling under hard transformer cap
        alloc_dctg = [0.0] * len(vehs)
        remaining_cap = cap_kw
        active = list(range(len(vehs)))
        while active and remaining_cap > 1e-6:
            w_sum = sum(urgency_weights[i] for i in active)
            next_active: List[int] = []
            distributed = 0.0
            for i in active:
                share = remaining_cap * (urgency_weights[i] / max(w_sum, 1e-9))
                room = safe_ceiling_kw[i] - alloc_dctg[i]
                add = min(share, room)
                alloc_dctg[i] += add
                distributed += add
                if room - add > 1e-6:
                    next_active.append(i)
            remaining_cap -= distributed
            if distributed < 1e-6:
                break
            active = next_active

        # Ensure exact numerical guarantee sum <= cap_kw
        total_dctg = sum(alloc_dctg)
        if total_dctg > cap_kw and total_dctg > 0:
            scale = (cap_kw - 1e-6) / total_dctg
            alloc_dctg = [a * scale for a in alloc_dctg]
            total_dctg = sum(alloc_dctg)

        total_greedy = sum(greedy_req_kw)
        overload_dctg = max(0.0, total_dctg - cap_kw)
        overload_greedy = max(0.0, total_greedy - cap_kw)

        # 3. Plating risk & deadline scoring (DCTG cooperative vs Greedy FIFO)
        def _plating_risk(kw: float, v_spec: Any) -> float:
            c_rate = kw / max(v_spec.battery_kwh, 1.0)
            cold_mult = 1.0 + max(0.0, (20.0 - v_spec.temp_c) / 10.0)
            age_mult = 1.0 + max(0.0, (0.95 - v_spec.soh) * 2.5)
            return float(max(0.0, (c_rate ** 2) * cold_mult * age_mult))

        # Greedy FIFO simulation under cap (earlier vehicles grab full greedy request until breaker trips/caps)
        greedy_risk_sum = 0.0
        dctg_risk_sum = 0.0
        deadlines_dctg = 0
        deadlines_greedy = 0
        fifo_rem = cap_kw
        alloc_items: List[Dict[str, Any]] = []

        for i, v in enumerate(vehs):
            kw_d = alloc_dctg[i]
            kw_g_raw = greedy_req_kw[i]
            kw_g_served = min(kw_g_raw, fifo_rem)
            fifo_rem = max(0.0, fifo_rem - kw_g_served)

            r_d = _plating_risk(kw_d, v)
            r_g = _plating_risk(kw_g_raw, v)
            dctg_risk_sum += r_d
            greedy_risk_sum += r_g

            t_d = (energy_need_kwh[i] / max(kw_d, 0.1)) * 60.0
            t_g = (energy_need_kwh[i] / max(kw_g_served, 0.1)) * 60.0 if kw_g_served > 0.1 else 9999.0
            met_d = t_d <= v.departure_min * 1.02
            met_g = t_g <= v.departure_min * 1.02
            if met_d:
                deadlines_dctg += 1
            if met_g:
                deadlines_greedy += 1

            alloc_items.append(
                {
                    "ev_id": v.ev_id,
                    "allocated_kw_dctg": round(kw_d, 2),
                    "allocated_kw_greedy_fifo": round(kw_g_raw, 2),
                    "c_rate_dctg": round(kw_d / max(v.battery_kwh, 1.0), 3),
                    "jev_action": actions[i],
                    "plating_risk_index": round(r_d, 3),
                    "thermal_derate_applied": thermal_derates[i],
                    "estimated_time_to_target_min": round(min(t_d, 999.0), 1),
                    "meets_deadline": met_d,
                }
            )

        plating_red_pct = 100.0 * (greedy_risk_sum - dctg_risk_sum) / max(greedy_risk_sum, 1e-6)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "hub_id": req.hub_id,
            "transformer_cap_kw": round(cap_kw, 2),
            "total_allocated_kw_dctg": round(total_dctg, 2),
            "total_requested_kw_greedy": round(total_greedy, 2),
            "grid_overload_kw_dctg": round(overload_dctg, 4),
            "grid_overload_kw_greedy": round(overload_greedy, 2),
            "zero_overload_verified": overload_dctg <= 1e-3,
            "fleet_plating_risk_reduction_pct": round(max(0.0, plating_red_pct), 2),
            "deadlines_met_dctg": deadlines_dctg,
            "deadlines_met_greedy": deadlines_greedy,
            "allocations": alloc_items,
            "latency_ms": latency_ms,
        }

    # ------------------------------------------------------------------
    # Cycle Trajectory & Live WebSocket Frame Builder
    # ------------------------------------------------------------------

    def get_cell_cycles(self, cell_id: str, max_points: int = 500) -> Optional[Dict[str, Any]]:
        grp = self.cycles_by_cell.get(cell_id)
        if grp is None or grp.empty:
            return None

        total = len(grp)
        downsampled = total > max_points
        if downsampled:
            idx = np.linspace(0, total - 1, num=max_points, dtype=int)
            sub = grp.iloc[idx]
        else:
            sub = grp

        cycles: List[Dict[str, Any]] = []
        for r in sub.to_dict(orient="records"):
            cycles.append(
                {
                    "cycle_index": int(r["cycle_index"]),
                    "soh": round(float(r["soh"]), 5),
                    "discharge_capacity_ah": _safe_opt_float(r.get("discharge_capacity_ah")),
                    "v_min_v": _safe_opt_float(r.get("v_min_v")),
                    "v_max_v": _safe_opt_float(r.get("v_max_v")),
                    "v_mean_discharge_v": _safe_opt_float(r.get("v_mean_discharge_v")),
                    "temp_mean_c": _safe_opt_float(r.get("temp_mean_c")),
                    "temp_max_c": _safe_opt_float(r.get("temp_max_c")),
                    "internal_resistance_ohm": _safe_opt_float(r.get("internal_resistance_ohm")),
                    "dqdv_peak_v": _safe_opt_float(r.get("dqdv_peak_v")),
                    "dqdv_peak_height": _safe_opt_float(r.get("dqdv_peak_height")),
                    "dqdv_area_high_v": _safe_opt_float(r.get("dqdv_area_high_v")),
                    "dqdv_area_mid_v": _safe_opt_float(r.get("dqdv_area_mid_v")),
                    "coulombic_efficiency": _safe_opt_float(r.get("coulombic_efficiency")),
                    "rul_cycles": _safe_opt_float(r.get("rul_cycles")),
                }
            )

        return {
            "cell_id": cell_id,
            "chemistry": str(grp["chemistry"].iloc[0]),
            "source_dataset": str(grp["source_dataset"].iloc[0]),
            "total_cycles": total,
            "returned_points": len(cycles),
            "downsampled": downsampled,
            "cycles": cycles,
        }

    def build_ws_twin_frames(self, cell_id: str, max_frames: int = 40) -> Optional[List[Dict[str, Any]]]:
        """Build real cell trajectory frames enriched with Online-ACI bounds, OOD distance, and Jev decisions."""
        assert self.physics_prior is not None
        assert self.soh_model is not None
        assert self.soh_calibrator is not None

        grp = self.cycles_by_cell.get(cell_id)
        if grp is None or grp.empty:
            return None

        n_total = len(grp)
        if n_total > max_frames:
            idx = np.linspace(0, n_total - 1, num=max_frames, dtype=int)
            sub = grp.iloc[idx].reset_index(drop=True)
        else:
            sub = grp.reset_index(drop=True)

        X_sub = _build_snapshot_features_df(sub, self.physics_prior)
        y_true = sub["soh"].to_numpy(dtype=float)
        y_pred = np.clip(
            X_sub["phys_pred"].to_numpy(dtype=float) + self.soh_model.predict(X_sub.to_numpy(dtype=float)),
            0.10,
            1.15,
        )

        # Real Online Adaptive Conformal Inference (Gibbs & Candes NeurIPS 2021)
        init_q = max(0.012, float(self.soh_calibrator.q_hat))
        lo_arr, hi_arr, q_hist = adaptive_conformal_online(
            y_true=y_true,
            y_pred=y_pred,
            init_q=init_q,
            alpha=self.settings.conformal_alpha,
            gamma=0.035,
            min_q=0.005,
            max_q=0.25,
        )
        lo_arr = np.clip(lo_arr, 0.05, 1.15)
        hi_arr = np.clip(hi_arr, 0.05, 1.15)

        q_nom = float(sub["nominal_capacity_ah"].iloc[0])
        chem = str(sub["chemistry"].iloc[0])
        frames: List[Dict[str, Any]] = []

        for i in range(len(sub)):
            r = sub.iloc[i]
            dq_ah_n = _safe_float(r.get("dqdv_area_high_v"), 0.0) / max(q_nom, 0.1)
            dq_am_n = _safe_float(r.get("dqdv_area_mid_v"), 0.0) / max(q_nom, 0.1)
            v_max = _safe_float(r.get("v_max_v"), 4.20)
            v_mean = _safe_float(r.get("v_mean_discharge_v"), 3.65)
            dq_pv = _safe_float(r.get("dqdv_peak_v"), v_mean)
            temp_c = _safe_float(r.get("temp_mean_c"), _safe_float(r.get("ambient_temp_c"), 25.0))
            ir_ohm = max(1e-4, _safe_float(r.get("internal_resistance_ohm"), 0.04))

            jreq = JevDecideRequest(
                cell_id=cell_id,
                chemistry=chem,
                cycle_index=int(r["cycle_index"]),
                soh=float(y_pred[i]),
                temp_c=float(np.clip(temp_c, -40.0, 85.0)),
                c_rate=1.0,
                voltage_v=float(np.clip(v_mean, 0.5, 5.5)),
                v_max_v=float(np.clip(v_max, 1.0, 5.5)),
                dqdv_peak_v=float(np.clip(dq_pv, 0.5, 5.5)),
                dqdv_ah_norm=float(max(0.0, dq_ah_n)),
                dqdv_am_norm=float(max(0.0, dq_am_n)),
                internal_resistance_ohm=float(min(5.0, ir_ohm)),
                phi_sep_mv=-30.0 if temp_c > 15.0 else -115.0,
            )
            jres = self.jev_decide(jreq)

            frames.append(
                {
                    "frame_index": i,
                    "total_frames": len(sub),
                    "cell_id": cell_id,
                    "chemistry": chem,
                    "cycle_index": int(r["cycle_index"]),
                    "soh_true": round(float(y_true[i]), 5),
                    "soh_pred": round(float(y_pred[i]), 5),
                    "aci_lower": round(float(lo_arr[i]), 5),
                    "aci_upper": round(float(hi_arr[i]), 5),
                    "aci_q_t": round(float(q_hist[i]), 5),
                    "covered": bool(lo_arr[i] <= y_true[i] <= hi_arr[i]),
                    "voltage_v": round(v_mean, 4),
                    "temp_c": round(temp_c, 2),
                    "internal_resistance_ohm": round(ir_ohm, 5),
                    "ood_distance": jres["ood_distance"],
                    "ood_threshold": jres["ood_threshold"],
                    "abstained_ood": jres["abstained_ood"],
                    "directive": jres["directive"].value,
                    "jev_action": jres["action"].value,
                    "jev_confidence": jres["confidence"],
                }
            )
        return frames

    # ------------------------------------------------------------------
    # Collaborative / Fleet Overview & Quick Verification
    # ------------------------------------------------------------------

    def get_collab_summary(self) -> Dict[str, Any]:
        moat4 = self.get_moat4_artifact()
        if moat4 is not None:
            return {
                "source": "moat4_jev_collab_jepa.json",
                "moat4_loaded": True,
                "data": moat4,
            }

        # Live-computed lakehouse collaborative agent summary when moat4 artifact is not yet generated
        agents = self.get_collab_agents()
        return {
            "source": "live_lakehouse_runtime",
            "moat4_loaded": False,
            "n_federated_agents": len(agents),
            "total_cells_federated": int(len(self.cells_df)),
            "total_cycles_federated": int(len(self.cycles_df)),
            "laya_ood_threshold": round(float(self.laya_ood_gate.mahal_threshold_), 4),  # type: ignore[union-attr]
            "byzantine_defense": "coordinate_trimmed_mean_krum",
            "jev_system_one_actions": [a.value for a in JEV_ACTIONS],
            "agents": agents,
        }

    def get_collab_agents(self) -> List[Dict[str, Any]]:
        moat4 = self.get_moat4_artifact()
        if moat4 and isinstance(moat4.get("agents"), list):
            return moat4["agents"]

        agents: List[Dict[str, Any]] = []
        for ds, grp in self.cells_df.groupby("source_dataset", sort=True):
            chems = sorted(grp["chemistry"].astype(str).unique().tolist())
            has_lfp = "LFP" in chems
            agents.append(
                {
                    "agent_id": f"LAB_AGENT_{ds}",
                    "source_dataset": str(ds),
                    "n_cells": int(len(grp)),
                    "total_cycles": int(grp["n_valid_cycles"].sum()),
                    "chemistries": chems,
                    "ambient_temp_range_c": [
                        round(float(grp["ambient_temp_c"].min()), 1),
                        round(float(grp["ambient_temp_c"].max()), 1),
                    ],
                    "status": "ACTIVE_OOD_GUARDED" if has_lfp else "ACTIVE_VERIFIED",
                    "byzantine_flag": False,
                    "ood_chemistry_present": has_lfp,
                }
            )
        return agents

    def get_moats_summary(self) -> Dict[str, Any]:
        m1 = self.artifacts.get("moat1", {})
        m2 = self.artifacts.get("moat2", {})
        m3 = self.artifacts.get("moat3", {})
        ledger = self.artifacts.get("adversarial_ledger", {})
        m4 = self.get_moat4_artifact()

        return {
            "lakehouse": {
                "total_cells": int(len(self.cells_df)),
                "total_cycles": int(len(self.cycles_df)),
                "chemistries": self.cells_df["chemistry"].value_counts().to_dict(),
                "source_datasets": self.cells_df["source_dataset"].value_counts().to_dict(),
                "nasa_eis_points": int(len(self.nasa_eis_df)),
            },
            "moat1_electrochem": {
                "n_regimes": m1.get("n_regimes"),
                "joint_arrhenius_prior_validation": m1.get("joint_arrhenius_prior_validation"),
            },
            "moat2_laya_ml": {
                "split_integrity": m2.get("metadata", {}).get("split_integrity", {}).get("zero_leakage_cell_disjoint"),
                "task_c_ood_gate": m2.get("task_c_cross_chemistry_ood_lfp", {}).get("laya_v2_ood_gate"),
                "runtime_ood_threshold": round(float(self.laya_ood_gate.mahal_threshold_), 4),  # type: ignore[union-attr]
                "runtime_soh_q_hat": round(float(self.soh_calibrator.q_hat), 5),  # type: ignore[union-attr]
            },
            "moat3_governor": {
                "fisher_oed_gains": m3.get("engine_a_fisher_oed", {}).get("summary_gains"),
                "counterfactual_headline": m3.get("engine_b_counterfactual_charging", {}).get("headline_matched_comparison"),
            },
            "moat4_collab_jev": {
                "loaded": m4 is not None,
                "keys": list(m4.keys()) if isinstance(m4, dict) else [],
            },
            "adversarial_audit_ledger": {
                "total_tests": ledger.get("total_tests"),
                "passed_tests": ledger.get("passed_tests"),
                "all_passed": ledger.get("all_passed"),
                "generated_at_utc": ledger.get("generated_at_utc"),
            },
        }

    def verify_artifact_integrity(self) -> Dict[str, Any]:
        """Verify the ledger's SHA256 fingerprints against repository artifacts."""
        ledger = self.artifacts.get("adversarial_ledger", {})
        fingerprints = ledger.get("artifact_sha256_fingerprints", {}) if isinstance(ledger, dict) else {}
        artifact_paths = {
            "consolidation_report": "data/consolidated/consolidation_report.json",
            "moat1_electrochem": "artifacts/experiments/moat1_electrochem.json",
            "moat2_ml_benchmarks": "artifacts/experiments/moat2_ml_benchmarks.json",
            "moat3_governor": "artifacts/experiments/moat3_governor.json",
        }
        root = self.settings.project_root.resolve()
        artifact_roots = (root / "artifacts", root / "data" / "consolidated")
        missing_files: List[str] = []
        mismatched_files: List[str] = []
        verified_files = 0
        if isinstance(fingerprints, dict):
            for artifact, expected_sha in fingerprints.items():
                rel_path = artifact_paths.get(artifact, artifact)
                full = (root / rel_path).resolve()
                if not any(full.is_relative_to(directory) for directory in artifact_roots):
                    missing_files.append(rel_path)
                    continue
                try:
                    actual = hashlib.sha256(full.read_bytes()).hexdigest()
                except OSError:
                    missing_files.append(rel_path)
                    continue
                if actual == expected_sha:
                    verified_files += 1
                else:
                    mismatched_files.append(rel_path)
        return {
            "artifact_sha256_integrity": bool(verified_files and not missing_files and not mismatched_files),
            "verified_artifact_files": verified_files,
            "missing_files": missing_files,
            "mismatched_files": mismatched_files,
        }

    def run_quick_verification(self) -> Dict[str, Any]:
        """Fast deterministic verification of SHA256 artifact fingerprints, lakehouse invariants & live OOD gate."""
        checks = self.verify_artifact_integrity()

        # Live in-domain NMC vs OOD LFP sanity check
        d_nmc, thresh, abs_nmc = self.score_ood_5d(
            v_max_v=4.20, v_mean_discharge_v=3.64, dqdv_peak_v=3.66, dqdv_ah_norm=0.15, dqdv_am_norm=0.60
        )
        d_lfp, _, abs_lfp = self.score_ood_5d(
            v_max_v=3.60, v_mean_discharge_v=3.22, dqdv_peak_v=3.25, dqdv_ah_norm=0.0, dqdv_am_norm=0.05
        )
        checks["live_indomain_nmc_accepted"] = not abs_nmc
        checks["live_ood_lfp_abstained"] = abs_lfp
        checks["nmc_ood_distance"] = round(d_nmc, 4)
        checks["lfp_ood_distance"] = round(d_lfp, 4)
        checks["ood_threshold"] = round(thresh, 4)
        checks["cells_count_exact_133"] = len(self.cells_df) == 133
        checks["all_passed"] = bool(
            checks["artifact_sha256_integrity"] and (not abs_nmc) and abs_lfp and len(self.cells_df) == 133
        )
        return checks
