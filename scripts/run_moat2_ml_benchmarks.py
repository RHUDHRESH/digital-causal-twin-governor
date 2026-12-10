"""
Moat 2 Execution Suite — SOTA Multi-Chemistry Battery AI/ML & Uncertainty Quantification.

Runs all three strict zero-leakage, cell-disjoint benchmark suites on the real 133-cell,
131,356-cycle, 6-lab, 5-chemistry Parquet lakehouse and audits every model with the
fail-closed Laya-v2 gatekeeper (`src/dctg/laya_v2.py`):

  - Task A1: Real-Time Diagnostic SOH Estimation (No Capacity Counter)
  - Task A2: Multi-Step Horizon SOH Forecasting (+50 Cycles Ahead on Unseen Cells)
  - Task B : Early-Life Cycle Life (log10 EOL) Prediction from First 50 Cycles
             (Both All 97 EOL-labeled cells & Strict 70 80%-SOH cells)
  - Task C : Hard Out-Of-Domain Cross-Chemistry Stress Test (Hold out ALL 18 LFP cells)
             + Laya-v2 Epistemic Abstention + Few-Shot Domain Adaptation & Online ACI

Outputs:
  - artifacts/experiments/moat2_ml_benchmarks.json
  - artifacts/figures/moat2_sota_benchmarks.png
  - artifacts/figures/moat2_ood_cross_chemistry.png
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dctg.laya_v2 import (
    LayaAuditReport,
    LayaConfig,
    SplitConformalCalibrator,
    audit_model,
    check_cell_disjoint,
)
from dctg.ml_engine import (
    A1_PIH_FEATURES,
    A1_RAW_ML_FEATURES,
    A2_PIH_FEATURES,
    A2_RAW_ML_FEATURES,
    OOD_MANIFOLD_COLS,
    ArrheniusPhysicsPrior,
    DCTGCausalNeuralNet,
    DCTGPhysicsInformedHybrid,
    LightGBMDirectBaseline,
    RidgeLinearBaseline,
    apply_chem_scale,
    build_causal_cycle_features,
    calibrate_regime_aware_conformal,
    prepare_early_life_dataframe,
    run_cross_chemistry_ood_stress_test,
    run_early_life_cv_benchmark,
    run_online_aci_per_cell,
    stratified_cell_split,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_moat2")

# Publication styling (Windows-native Unicode-complete sans-serif + custom mathtext)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "Calibri", "Tahoma"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Segoe UI",
        "mathtext.it": "Segoe UI:italic",
        "mathtext.bf": "Segoe UI:bold",
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
        "savefig.dpi": 220,
    }
)


def _audit_both_regimes(
    model_name: str,
    task_name: str,
    train_cells: List[str],
    cal_cells: List[str],
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    abstain_mask: np.ndarray,
    baseline_pred: Optional[np.ndarray],
    is_baseline: bool = False,
) -> Dict[str, Any]:
    cfg = LayaConfig(
        alpha=0.10,
        min_marginal_coverage=0.85,
        min_regime_coverage=0.78,
        min_regime_n=20,
        max_abstention_rate=0.25,
        max_physics_violation_rate=0.01,
        require_beat_baseline=(not is_baseline),
        min_relative_improvement=0.03,
    )
    rep_chem: LayaAuditReport = audit_model(
        model_name=model_name,
        task_name=f"{task_name}_by_chem",
        train_cells=train_cells,
        cal_cells=cal_cells,
        test_df=test_df,
        y_true=y_true,
        y_pred=y_pred,
        y_lo=y_lo,
        y_hi=y_hi,
        abstain_mask=abstain_mask,
        baseline_pred=None if is_baseline else baseline_pred,
        regime_col="chemistry",
        phys_bounds=(0.05, 1.15),
        config=cfg,
    )
    rep_stage: LayaAuditReport = audit_model(
        model_name=model_name,
        task_name=f"{task_name}_by_stage",
        train_cells=train_cells,
        cal_cells=cal_cells,
        test_df=test_df,
        y_true=y_true,
        y_pred=y_pred,
        y_lo=y_lo,
        y_hi=y_hi,
        abstain_mask=abstain_mask,
        baseline_pred=None if is_baseline else baseline_pred,
        regime_col="soh_stage",
        phys_bounds=(0.05, 1.15),
        config=cfg,
    )
    passed_all = bool(rep_chem.passed and rep_stage.passed)
    return {
        "model_name": model_name,
        "passed_all_laya_gates": passed_all,
        "passed_chem_gate": rep_chem.passed,
        "passed_stage_gate": rep_stage.passed,
        "metrics": rep_chem.metrics,
        "checks_chem": rep_chem.checks,
        "checks_stage": rep_stage.checks,
        "regime_by_chemistry": rep_chem.regime_metrics,
        "regime_by_soh_stage": rep_stage.regime_metrics,
        "refusal_reasons": list(dict.fromkeys(rep_chem.refusal_reasons + rep_stage.refusal_reasons)),
    }


def run_task_a(
    feat_df: pd.DataFrame,
    train_cells: List[str],
    cal_cells: List[str],
    test_cells: List[str],
    horizon: int = 50,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run Task A1 (Diagnostic SOH) and Task A2 (+50 Cycle Horizon Forecast)."""
    tr_full = feat_df[feat_df["cell_id"].isin(train_cells)].copy().reset_index(drop=True)
    ca_full = feat_df[feat_df["cell_id"].isin(cal_cells)].copy().reset_index(drop=True)
    te_full = feat_df[feat_df["cell_id"].isin(test_cells)].copy().reset_index(drop=True)

    # Fit Mechanistic Arrhenius-SEI Physics Prior strictly on Train cells
    logger.info("Fitting ArrheniusPhysicsPrior on %d train cells...", len(train_cells))
    phys = ArrheniusPhysicsPrior().fit(tr_full)
    for d in (tr_full, ca_full, te_full):
        d["phys_pred_a1"] = phys.predict_a1(d)
        p_a2, p_d50 = phys.predict_a2_anchored(d, horizon=horizon)
        d["phys_pred_a2"] = p_a2
        d["phys_delta_50"] = p_d50

    ood_tr = tr_full[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float)

    # =========================================================================
    # TASK A1: Instantaneous Diagnostic SOH (NO Capacity Counter)
    # =========================================================================
    logger.info("=== Running Task A1: Diagnostic SOH (No Capacity Counter) ===")
    y_tr_a1 = tr_full["soh"].to_numpy(dtype=float)
    y_ca_a1 = ca_full["soh"].to_numpy(dtype=float)
    y_te_a1 = te_full["soh"].to_numpy(dtype=float)

    # 1. Physics Prior Baseline
    p_ca_a1 = ca_full["phys_pred_a1"].to_numpy()
    p_te_a1 = te_full["phys_pred_a1"].to_numpy()
    cal_p1 = SplitConformalCalibrator(alpha=0.10, ood_threshold=4.5).fit_ood(ood_tr)
    cal_p1.calibrate(y_ca_a1, p_ca_a1, cell_ids_cal=ca_full["cell_id"].astype(str).tolist())
    lo_p1, hi_p1, abst_p1 = cal_p1.predict_interval(
        p_te_a1, X=te_full[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float), clip_min=0.05, clip_max=1.12
    )

    # 2. Pure ML: Ridge-Linear
    logger.info("Training Task A1: Ridge-Linear...")
    m_ridge_a1 = RidgeLinearBaseline(A1_RAW_ML_FEATURES).fit(tr_full, y_tr_a1)
    r_ca_a1, r_te_a1 = m_ridge_a1.predict(ca_full), m_ridge_a1.predict(te_full)
    cal_r1 = SplitConformalCalibrator(alpha=0.10, ood_threshold=4.5).fit_ood(ood_tr)
    cal_r1.calibrate(y_ca_a1, r_ca_a1, cell_ids_cal=ca_full["cell_id"].astype(str).tolist())
    lo_r1, hi_r1, abst_r1 = cal_r1.predict_interval(
        r_te_a1, X=te_full[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float), clip_min=0.05, clip_max=1.12
    )

    # 3. Pure ML: LightGBM-Direct (Homoscedastic conformal)
    logger.info("Training Task A1: LightGBM-Direct...")
    m_lgb_a1 = LightGBMDirectBaseline(A1_RAW_ML_FEATURES, seed=42).fit(tr_full, y_tr_a1)
    l_ca_a1, l_te_a1 = m_lgb_a1.predict(ca_full), m_lgb_a1.predict(te_full)
    cal_l1 = SplitConformalCalibrator(alpha=0.10, ood_threshold=4.5).fit_ood(ood_tr)
    cal_l1.calibrate(y_ca_a1, l_ca_a1, cell_ids_cal=ca_full["cell_id"].astype(str).tolist())
    lo_l1, hi_l1, abst_l1 = cal_l1.predict_interval(
        l_te_a1, X=te_full[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float), clip_min=0.05, clip_max=1.12
    )

    # 4. DCTG-PIH (Physics-Informed Hybrid + Heteroscedastic Conformal)
    logger.info("Training Task A1: DCTG-PIH...")
    m_pih_a1 = DCTGPhysicsInformedHybrid(A1_PIH_FEATURES, phys_col="phys_pred_a1", seed=42).fit(
        tr_full, y_tr_a1
    )
    h_ca_a1, h_te_a1 = m_pih_a1.predict(ca_full), m_pih_a1.predict(te_full)
    sc_ca_h1, sc_te_h1 = m_pih_a1.predict_scale(ca_full), m_pih_a1.predict_scale(te_full)
    cal_h1, cm_h1 = calibrate_regime_aware_conformal(
        ca_full, y_ca_a1, h_ca_a1, sc_ca_h1, ood_tr, alpha=0.10, ood_threshold=4.5
    )
    sc_te_h1_adj = apply_chem_scale(te_full, sc_te_h1, cm_h1)
    lo_h1, hi_h1, abst_h1 = cal_h1.predict_interval(
        h_te_a1,
        scale=sc_te_h1_adj,
        X=te_full[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float),
        clip_min=0.05,
        clip_max=1.12,
    )
    lo_h1_aci, hi_h1_aci, _ = run_online_aci_per_cell(
        te_full, y_te_a1, h_te_a1, init_half_width=cal_h1.q_hat * sc_te_h1_adj, alpha=0.10, gamma=0.045
    )

    # 5. DCTG-CausalNet (Multi-Scale Residual Neural Net + Heteroscedastic Split + Online ACI)
    logger.info("Training Task A1: DCTG-CausalNet...")
    m_cnn_a1 = DCTGCausalNeuralNet(A1_PIH_FEATURES, phys_col="phys_pred_a1", seed=42).fit(
        tr_full, y_tr_a1
    )
    n_ca_a1, n_te_a1 = m_cnn_a1.predict(ca_full), m_cnn_a1.predict(te_full)
    sc_ca_n1, sc_te_n1 = m_cnn_a1.predict_scale(ca_full), m_cnn_a1.predict_scale(te_full)
    cal_n1, cm_n1 = calibrate_regime_aware_conformal(
        ca_full, y_ca_a1, n_ca_a1, sc_ca_n1, ood_tr, alpha=0.10, ood_threshold=4.5
    )
    sc_te_n1_adj = apply_chem_scale(te_full, sc_te_n1, cm_n1)
    lo_n1, hi_n1, abst_n1 = cal_n1.predict_interval(
        n_te_a1,
        scale=sc_te_n1_adj,
        X=te_full[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float),
        clip_min=0.05,
        clip_max=1.12,
    )
    # Online ACI variant on unseen test cells
    lo_n1_aci, hi_n1_aci, _ = run_online_aci_per_cell(
        te_full, y_te_a1, n_te_a1, init_half_width=cal_n1.q_hat * sc_te_n1_adj, alpha=0.10, gamma=0.045
    )

    a1_results: Dict[str, Any] = {
        "task": "Task A1 — Instantaneous Diagnostic SOH (No Capacity Counter)",
        "n_train_cells": len(train_cells),
        "n_cal_cells": len(cal_cells),
        "n_test_cells": len(test_cells),
        "n_train_cycles": int(len(tr_full)),
        "n_cal_cycles": int(len(ca_full)),
        "n_test_cycles": int(len(te_full)),
        "physics_prior_params": phys.summary_dict(),
        "pih_top_features": m_pih_a1.feature_importances(),
        "models": {
            "Physics-Arrhenius-SEI": _audit_both_regimes(
                "Physics-Arrhenius-SEI", "A1", train_cells, cal_cells, te_full,
                y_te_a1, p_te_a1, lo_p1, hi_p1, abst_p1, None, is_baseline=True
            ),
            "Ridge-Linear": _audit_both_regimes(
                "Ridge-Linear", "A1", train_cells, cal_cells, te_full,
                y_te_a1, r_te_a1, lo_r1, hi_r1, abst_r1, p_te_a1
            ),
            "LightGBM-Direct": _audit_both_regimes(
                "LightGBM-Direct", "A1", train_cells, cal_cells, te_full,
                y_te_a1, l_te_a1, lo_l1, hi_l1, abst_l1, p_te_a1
            ),
            "DCTG-PIH": _audit_both_regimes(
                "DCTG-PIH", "A1", train_cells, cal_cells, te_full,
                y_te_a1, h_te_a1, lo_h1, hi_h1, abst_h1, p_te_a1
            ),
            "DCTG-PIH (Online-ACI)": _audit_both_regimes(
                "DCTG-PIH (Online-ACI)", "A1", train_cells, cal_cells, te_full,
                y_te_a1, h_te_a1, lo_h1_aci, hi_h1_aci, abst_h1, p_te_a1
            ),
            "DCTG-CausalNet (Split)": _audit_both_regimes(
                "DCTG-CausalNet (Split)", "A1", train_cells, cal_cells, te_full,
                y_te_a1, n_te_a1, lo_n1, hi_n1, abst_n1, p_te_a1
            ),
            "DCTG-CausalNet (Online-ACI)": _audit_both_regimes(
                "DCTG-CausalNet (Online-ACI)", "A1", train_cells, cal_cells, te_full,
                y_te_a1, n_te_a1, lo_n1_aci, hi_n1_aci, abst_n1, p_te_a1
            ),
        },
    }

    # =========================================================================
    # TASK A2: Multi-Step Horizon SOH Forecasting (+50 Cycles Ahead)
    # =========================================================================
    logger.info("=== Running Task A2: Multi-Step SOH Forecasting (+%d Cycles) ===", horizon)
    tr_a2 = tr_full[tr_full["soh_next_50"].notna()].copy().reset_index(drop=True)
    ca_a2 = ca_full[ca_full["soh_next_50"].notna()].copy().reset_index(drop=True)
    te_a2 = te_full[te_full["soh_next_50"].notna()].copy().reset_index(drop=True)

    # Recompute SOH stage on target horizon SOH so regime coverage checks late-life accurately
    te_a2["soh_stage"] = pd.cut(
        te_a2["soh_next_50"],
        bins=[0.0, 0.70, 0.80, 0.90, 1.25],
        labels=["EOL_Severe(<0.70)", "Aging(0.70-0.80)", "MidLife(0.80-0.90)", "EarlyLife(>=0.90)"],
    ).astype(str)

    y_tr_a2 = tr_a2["soh_next_50"].to_numpy(dtype=float)
    y_ca_a2 = ca_a2["soh_next_50"].to_numpy(dtype=float)
    y_te_a2 = te_a2["soh_next_50"].to_numpy(dtype=float)
    ood_tr_a2 = tr_a2[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float)
    ood_te_a2 = te_a2[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float)

    tr_cells_a2 = sorted(tr_a2["cell_id"].unique().tolist())
    ca_cells_a2 = sorted(ca_a2["cell_id"].unique().tolist())
    te_cells_a2 = sorted(te_a2["cell_id"].unique().tolist())

    # 1. Anchored Physics Prior Baseline
    p_ca_a2 = ca_a2["phys_pred_a2"].to_numpy()
    p_te_a2 = te_a2["phys_pred_a2"].to_numpy()
    cal_p2 = SplitConformalCalibrator(alpha=0.10, ood_threshold=4.5).fit_ood(ood_tr_a2)
    cal_p2.calibrate(y_ca_a2, p_ca_a2, cell_ids_cal=ca_a2["cell_id"].astype(str).tolist())
    lo_p2, hi_p2, abst_p2 = cal_p2.predict_interval(p_te_a2, X=ood_te_a2, clip_min=0.05, clip_max=1.12)

    # 2. Pure ML: Ridge-Linear
    logger.info("Training Task A2: Ridge-Linear...")
    m_ridge_a2 = RidgeLinearBaseline(A2_RAW_ML_FEATURES).fit(tr_a2, y_tr_a2)
    r_ca_a2, r_te_a2 = m_ridge_a2.predict(ca_a2), m_ridge_a2.predict(te_a2)
    cal_r2 = SplitConformalCalibrator(alpha=0.10, ood_threshold=4.5).fit_ood(ood_tr_a2)
    cal_r2.calibrate(y_ca_a2, r_ca_a2, cell_ids_cal=ca_a2["cell_id"].astype(str).tolist())
    lo_r2, hi_r2, abst_r2 = cal_r2.predict_interval(r_te_a2, X=ood_te_a2, clip_min=0.05, clip_max=1.12)

    # 3. Pure ML: LightGBM-Direct
    logger.info("Training Task A2: LightGBM-Direct...")
    m_lgb_a2 = LightGBMDirectBaseline(A2_RAW_ML_FEATURES, seed=42).fit(tr_a2, y_tr_a2)
    l_ca_a2, l_te_a2 = m_lgb_a2.predict(ca_a2), m_lgb_a2.predict(te_a2)
    cal_l2 = SplitConformalCalibrator(alpha=0.10, ood_threshold=4.5).fit_ood(ood_tr_a2)
    cal_l2.calibrate(y_ca_a2, l_ca_a2, cell_ids_cal=ca_a2["cell_id"].astype(str).tolist())
    lo_l2, hi_l2, abst_l2 = cal_l2.predict_interval(l_te_a2, X=ood_te_a2, clip_min=0.05, clip_max=1.12)

    # 4. DCTG-PIH (Physics-Informed Hybrid + Heteroscedastic Conformal)
    logger.info("Training Task A2: DCTG-PIH...")
    m_pih_a2 = DCTGPhysicsInformedHybrid(A2_PIH_FEATURES, phys_col="phys_pred_a2", seed=42).fit(
        tr_a2, y_tr_a2
    )
    h_ca_a2, h_te_a2 = m_pih_a2.predict(ca_a2), m_pih_a2.predict(te_a2)
    sc_ca_h2, sc_te_h2 = m_pih_a2.predict_scale(ca_a2), m_pih_a2.predict_scale(te_a2)
    cal_h2, cm_h2 = calibrate_regime_aware_conformal(
        ca_a2, y_ca_a2, h_ca_a2, sc_ca_h2, ood_tr_a2, alpha=0.10, ood_threshold=4.5
    )
    sc_te_h2_adj = apply_chem_scale(te_a2, sc_te_h2, cm_h2)
    lo_h2, hi_h2, abst_h2 = cal_h2.predict_interval(
        h_te_a2, scale=sc_te_h2_adj, X=ood_te_a2, clip_min=0.05, clip_max=1.12
    )
    lo_h2_aci, hi_h2_aci, _ = run_online_aci_per_cell(
        te_a2, y_te_a2, h_te_a2, init_half_width=cal_h2.q_hat * sc_te_h2_adj, alpha=0.10, gamma=0.05
    )

    # 5. DCTG-CausalNet (Multi-Scale Causal Neural Net + Split & Online ACI)
    logger.info("Training Task A2: DCTG-CausalNet...")
    m_cnn_a2 = DCTGCausalNeuralNet(A2_PIH_FEATURES, phys_col="phys_pred_a2", seed=42).fit(
        tr_a2, y_tr_a2
    )
    n_ca_a2, n_te_a2 = m_cnn_a2.predict(ca_a2), m_cnn_a2.predict(te_a2)
    sc_ca_n2, sc_te_n2 = m_cnn_a2.predict_scale(ca_a2), m_cnn_a2.predict_scale(te_a2)
    cal_n2, cm_n2 = calibrate_regime_aware_conformal(
        ca_a2, y_ca_a2, n_ca_a2, sc_ca_n2, ood_tr_a2, alpha=0.10, ood_threshold=4.5
    )
    sc_te_n2_adj = apply_chem_scale(te_a2, sc_te_n2, cm_n2)
    lo_n2, hi_n2, abst_n2 = cal_n2.predict_interval(
        n_te_a2, scale=sc_te_n2_adj, X=ood_te_a2, clip_min=0.05, clip_max=1.12
    )
    lo_n2_aci, hi_n2_aci, q_n2_aci = run_online_aci_per_cell(
        te_a2, y_te_a2, n_te_a2, init_half_width=cal_n2.q_hat * sc_te_n2_adj, alpha=0.10, gamma=0.05
    )

    a2_results: Dict[str, Any] = {
        "task": f"Task A2 — Multi-Step SOH Forecasting (+{horizon} Cycles Ahead)",
        "horizon_cycles": horizon,
        "n_train_cells": len(tr_cells_a2),
        "n_cal_cells": len(ca_cells_a2),
        "n_test_cells": len(te_cells_a2),
        "n_train_cycles": int(len(tr_a2)),
        "n_cal_cycles": int(len(ca_a2)),
        "n_test_cycles": int(len(te_a2)),
        "pih_top_features": m_pih_a2.feature_importances(),
        "models": {
            "Physics-Arrhenius-SEI": _audit_both_regimes(
                "Physics-Arrhenius-SEI", "A2", tr_cells_a2, ca_cells_a2, te_a2,
                y_te_a2, p_te_a2, lo_p2, hi_p2, abst_p2, None, is_baseline=True
            ),
            "Ridge-Linear": _audit_both_regimes(
                "Ridge-Linear", "A2", tr_cells_a2, ca_cells_a2, te_a2,
                y_te_a2, r_te_a2, lo_r2, hi_r2, abst_r2, p_te_a2
            ),
            "LightGBM-Direct": _audit_both_regimes(
                "LightGBM-Direct", "A2", tr_cells_a2, ca_cells_a2, te_a2,
                y_te_a2, l_te_a2, lo_l2, hi_l2, abst_l2, p_te_a2
            ),
            "DCTG-PIH": _audit_both_regimes(
                "DCTG-PIH", "A2", tr_cells_a2, ca_cells_a2, te_a2,
                y_te_a2, h_te_a2, lo_h2, hi_h2, abst_h2, p_te_a2
            ),
            "DCTG-PIH (Online-ACI)": _audit_both_regimes(
                "DCTG-PIH (Online-ACI)", "A2", tr_cells_a2, ca_cells_a2, te_a2,
                y_te_a2, h_te_a2, lo_h2_aci, hi_h2_aci, abst_h2, p_te_a2
            ),
            "DCTG-CausalNet (Split)": _audit_both_regimes(
                "DCTG-CausalNet (Split)", "A2", tr_cells_a2, ca_cells_a2, te_a2,
                y_te_a2, n_te_a2, lo_n2, hi_n2, abst_n2, p_te_a2
            ),
            "DCTG-CausalNet (Online-ACI)": _audit_both_regimes(
                "DCTG-CausalNet (Online-ACI)", "A2", tr_cells_a2, ca_cells_a2, te_a2,
                y_te_a2, n_te_a2, lo_n2_aci, hi_n2_aci, abst_n2, p_te_a2
            ),
        },
    }

    # Pick the sharpest unseen knee-point test cell for the Online ACI showcase panel!
    best_knee_cell = None
    best_knee_score = -1.0
    for cid, grp_idx in te_a2.groupby("cell_id").groups.items():
        pos = te_a2.index.get_indexer(grp_idx)
        if len(pos) < 150:
            continue
        sub = te_a2.iloc[pos].sort_values("cycle_index")
        s_arr = sub["soh_next_50"].to_numpy()
        n = len(s_arr)
        early_sl = (s_arr[int(0.4 * n)] - s_arr[0]) / max(1, int(0.4 * n))
        late_sl = (s_arr[-1] - s_arr[int(0.7 * n)]) / max(1, n - 1 - int(0.7 * n))
        drop_tot = s_arr[0] - s_arr[-1]
        if drop_tot > 0.25 and late_sl < early_sl:
            score = (late_sl / min(-1e-6, early_sl)) * drop_tot
            if score > best_knee_score:
                best_knee_score = score
                best_knee_cell = str(cid)

    # Fallback if no extreme drop cell happened to land in test
    if best_knee_cell is None:
        best_knee_cell = str(
            te_a2.groupby("cell_id")["soh_next_50"].agg(lambda s: s.max() - s.min()).idxmax()
        )

    pos_k = te_a2.index[te_a2["cell_id"] == best_knee_cell].to_numpy()
    ord_k = pos_k[np.argsort(te_a2.iloc[pos_k]["cycle_index"].to_numpy())]
    # Compare static constant-width split conformal vs Online ACI on this unseen knee cell
    static_q_const = cal_l2.q_hat
    lo_const = np.clip(n_te_a2[ord_k] - static_q_const, 0.05, 1.12)
    hi_const = np.clip(n_te_a2[ord_k] + static_q_const, 0.05, 1.12)

    knee_trace = {
        "cell_id": best_knee_cell,
        "chemistry": str(te_a2.iloc[ord_k[0]]["chemistry"]),
        "source_dataset": str(te_a2.iloc[ord_k[0]]["source_dataset"]),
        "cycles": (te_a2.iloc[ord_k]["cycle_index"].to_numpy() + horizon).tolist(),
        "y_true": y_te_a2[ord_k].tolist(),
        "y_pred_phys": p_te_a2[ord_k].tolist(),
        "y_pred_pih": h_te_a2[ord_k].tolist(),
        "y_pred_causal": n_te_a2[ord_k].tolist(),
        "lo_static_homosc": lo_const.tolist(),
        "hi_static_homosc": hi_const.tolist(),
        "lo_aci": lo_n2_aci[ord_k].tolist(),
        "hi_aci": hi_n2_aci[ord_k].tolist(),
        "q_aci": q_n2_aci[ord_k].tolist(),
        "static_homosc_cov": round(
            float(np.mean((y_te_a2[ord_k] >= lo_const) & (y_te_a2[ord_k] <= hi_const))), 4
        ),
        "aci_cov": round(
            float(np.mean((y_te_a2[ord_k] >= lo_n2_aci[ord_k]) & (y_te_a2[ord_k] <= hi_n2_aci[ord_k]))), 4
        ),
    }

    return a1_results, a2_results, knee_trace


# ---------------------------------------------------------------------------
# Publication Figures
# ---------------------------------------------------------------------------

def plot_sota_benchmarks(
    a1: Dict[str, Any],
    a2: Dict[str, Any],
    task_b_97: Dict[str, Any],
    task_b_70: Dict[str, Any],
    knee_trace: Dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), constrained_layout=True)
    fig.suptitle(
        "Moat 2: Multi-Chemistry Battery AI/ML & Fail-Closed Laya-v2 Conformal Benchmarks\n"
        "(133 Real Cells | 131,356 Cycles | 6 Labs | 5 Chemistries | Strict Cell-Disjoint Splits)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )

    # -------------------------------------------------------------------------
    # Panel A: Task A1 & A2 Cell-Weighted MAE + Laya-v2 PASS/FAIL Badges
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    model_order = [
        ("Physics-Arrhenius-SEI", "Physics\nArrhenius"),
        ("Ridge-Linear", "Ridge\nLinear"),
        ("LightGBM-Direct", "LightGBM\nDirect"),
        ("DCTG-PIH", "DCTG-PIH\n(Hybrid)"),
        ("DCTG-CausalNet (Online-ACI)", "DCTG-Causal\n(Online ACI)"),
    ]
    x = np.arange(len(model_order))
    w = 0.36

    a1_maes = [a1["models"][k]["metrics"]["cell_weighted_mae"] * 100.0 for k, _ in model_order]
    a2_maes = [a2["models"][k]["metrics"]["cell_weighted_mae"] * 100.0 for k, _ in model_order]
    a1_pass = [a1["models"][k]["passed_all_laya_gates"] for k, _ in model_order]
    a2_pass = [a2["models"][k]["passed_all_laya_gates"] for k, _ in model_order]

    bars1 = ax.bar(x - w / 2, a1_maes, width=w, color="#2563EB", alpha=0.90, label="Task A1: Diagnostic SOH (No Q Counter)")
    bars2 = ax.bar(x + w / 2, a2_maes, width=w, color="#0D9488", alpha=0.90, label="Task A2: +50-Cycle Horizon Forecast")

    ymax = max(max(a1_maes), max(a2_maes)) * 1.28
    ax.set_ylim(0, ymax)

    for b, val, ok in zip(bars1, a1_maes, a1_pass):
        badge = "PASS" if ok else "FAIL"
        col = "#15803D" if ok else "#B91C1C"
        ax.text(
            b.get_x() + b.get_width() / 2,
            val + ymax * 0.015,
            f"{val:.2f}%\n[{badge}]",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=col,
        )
    for b, val, ok in zip(bars2, a2_maes, a2_pass):
        badge = "PASS" if ok else "FAIL"
        col = "#15803D" if ok else "#B91C1C"
        ax.text(
            b.get_x() + b.get_width() / 2,
            val + ymax * 0.015,
            f"{val:.2f}%\n[{badge}]",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=col,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in model_order])
    ax.set_ylabel("Cell-Weighted MAE (% SOH)")
    ax.set_title("A. Unseen-Cell Accuracy & Laya-v2 Audit Gate Verdict")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # -------------------------------------------------------------------------
    # Panel B: Task B Early-Life Cycle Life Parity Plot with Conformal Bands
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    recs = pd.DataFrame(task_b_97["parity_records"])
    chem_colors = {
        "LCO": "#E11D48",
        "LFP": "#16A34A",
        "NCA": "#2563EB",
        "NMC": "#D97706",
        "NMC_LCO": "#7C3AED",
    }
    for chem, grp in recs.groupby("chemistry"):
        y_t = grp["y_true_cycles"].to_numpy()
        y_p = grp["y_pred_pih_cycles"].to_numpy()
        y_lo = grp["y_lo_pih_cycles"].to_numpy()
        y_hi = grp["y_hi_pih_cycles"].to_numpy()
        yerr = np.vstack([np.maximum(0, y_p - y_lo), np.maximum(0, y_hi - y_p)])
        ax.errorbar(
            y_t,
            y_p,
            yerr=yerr,
            fmt="o",
            markersize=5.2,
            elinewidth=0.9,
            capsize=2.0,
            alpha=0.78,
            color=chem_colors.get(str(chem), "#475569"),
            label=f"{chem} (n={len(grp)})",
        )

    lims = [50, 5500]
    ax.plot(lims, lims, "--", color="#0F172A", linewidth=1.2, label="Ideal Parity (1:1)")
    ax.fill_between(lims, [v * 0.80 for v in lims], [v * 1.20 for v in lims], color="#94A3B8", alpha=0.14, label="±20% Band")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    log_fmt = mtick.FuncFormatter(lambda v, _: f"{int(round(v)):,}" if v >= 1 else f"{v:g}")
    ax.xaxis.set_major_formatter(log_fmt)
    ax.yaxis.set_major_formatter(log_fmt)
    ax.xaxis.set_minor_formatter(mtick.NullFormatter())
    ax.yaxis.set_minor_formatter(mtick.NullFormatter())
    ax.set_xticks([50, 100, 200, 500, 1000, 2000, 5000])
    ax.set_yticks([50, 100, 200, 500, 1000, 2000, 5000])
    ax.set_xlabel("Observed Cycle Life (cycles, log scale)")
    ax.set_ylabel("DCTG-PIH-LifeNet Predicted EOL (cycles, log scale)")
    m97 = task_b_97["models"]["DCTG-PIH-LifeNet"]
    m70 = task_b_70["models"]["DCTG-PIH-LifeNet"]
    ax.set_title("B. Early-Life EOL Prediction from First 50 Cycles (5-Fold CV)")
    ax.text(
        0.03,
        0.96,
        f"All 97 EOL Cells (90% CI):\n"
        f"  MAPE = {m97['mape_pct']:.1f}% | R²(log10) = {m97['r2_log10']:.3f} | Cov = {m97['conformal_coverage']*100:.1f}%\n"
        f"Strict 70 SOH80 Cells:\n"
        f"  MAPE = {m70['mape_pct']:.1f}% | R²(log10) = {m70['r2_log10']:.3f} | Cov = {m70['conformal_coverage']*100:.1f}%",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.grid(True, which="major", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel C: Per-Regime Conformal Coverage & Interval Width (Task A1: DCTG-PIH vs LightGBM)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    pih_chem = a1["models"]["DCTG-PIH"]["regime_by_chemistry"]
    lgb_chem = a1["models"]["LightGBM-Direct"]["regime_by_chemistry"]
    pih_stage = a1["models"]["DCTG-PIH"]["regime_by_soh_stage"]
    lgb_stage = a1["models"]["LightGBM-Direct"]["regime_by_soh_stage"]

    reg_labels = [
        ("LCO", "chem"),
        ("LFP", "chem"),
        ("NCA", "chem"),
        ("NMC", "chem"),
        ("NMC_LCO", "chem"),
        ("EarlyLife(>=0.90)", "stage"),
        ("MidLife(0.80-0.90)", "stage"),
        ("Aging(0.70-0.80)", "stage"),
        ("EOL_Severe(<0.70)", "stage"),
    ]
    short_lbl = ["LCO", "LFP", "NCA", "NMC", "NMC\nLCO", "Early\n≥90%", "Mid\n80-90%", "Aging\n70-80%", "Severe\n<70%"]

    pih_covs, lgb_covs, pih_ws = [], [], []
    for key, kind in reg_labels:
        d_p = pih_chem if kind == "chem" else pih_stage
        d_l = lgb_chem if kind == "chem" else lgb_stage
        pih_covs.append(d_p.get(key, {}).get("coverage", 0.0) * 100.0)
        lgb_covs.append(d_l.get(key, {}).get("coverage", 0.0) * 100.0)
        pih_ws.append(d_p.get(key, {}).get("mean_width", 0.0) * 100.0)

    xr = np.arange(len(reg_labels))
    ax.bar(xr - 0.19, lgb_covs, width=0.38, color="#94A3B8", alpha=0.85, label="LightGBM-Direct (Homosc. Cov %)")
    ax.bar(xr + 0.19, pih_covs, width=0.38, color="#2563EB", alpha=0.92, label="DCTG-PIH (Heterosc. Cov %)")
    ax.axhline(90.0, color="#0F172A", linestyle="--", linewidth=1.1, label="Nominal Target (90%)")
    ax.axhline(78.0, color="#DC2626", linestyle=":", linewidth=1.3, label="Laya-v2 Regime Gate (78%)")
    ax.axvline(4.5, color="#64748B", linestyle="-.", linewidth=0.9, alpha=0.6)

    ax2 = ax.twinx()
    ax2.plot(xr + 0.19, pih_ws, "D-", color="#D97706", linewidth=1.6, markersize=4.8, label="DCTG-PIH Mean Width (% SOH)")
    ax2.set_ylabel("Mean Interval Width (% SOH)", color="#B45309")
    ax2.tick_params(axis="y", labelcolor="#B45309")
    ax2.set_ylim(0, max(pih_ws) * 1.45)

    ax.set_xticks(xr)
    ax.set_xticklabels(short_lbl, fontsize=8.2)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Empirical Conformal Coverage (%)")
    ax.set_title("C. Task A1 Coverage & Adaptive Width Across Chemistries & SOH Stages")
    ax.grid(axis="y", linestyle="--", alpha=0.30)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel D: Online Adaptive Conformal Inference (ACI) on Unseen Knee-Point Cell
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    cyc = np.asarray(knee_trace["cycles"])
    yt = np.asarray(knee_trace["y_true"]) * 100.0
    yp_phys = np.asarray(knee_trace["y_pred_phys"]) * 100.0
    yp_c = np.asarray(knee_trace["y_pred_causal"]) * 100.0
    lo_st = np.asarray(knee_trace["lo_static_homosc"]) * 100.0
    hi_st = np.asarray(knee_trace["hi_static_homosc"]) * 100.0
    lo_aci = np.asarray(knee_trace["lo_aci"]) * 100.0
    hi_aci = np.asarray(knee_trace["hi_aci"]) * 100.0

    ax.fill_between(
        cyc, lo_aci, hi_aci, color="#0D9488", alpha=0.24,
        label=f"Online ACI 90% Band (Cov={knee_trace['aci_cov']*100:.1f}%)"
    )
    ax.plot(cyc, lo_st, ":", color="#DC2626", linewidth=1.1, alpha=0.75,
            label=f"Static Homosc. Bounds (Cov={knee_trace['static_homosc_cov']*100:.1f}%)")
    ax.plot(cyc, hi_st, ":", color="#DC2626", linewidth=1.1, alpha=0.75)
    ax.plot(cyc, yt, color="#0F172A", linewidth=2.0, label="Ground-Truth SOH(t+50)")
    ax.plot(cyc, yp_c, color="#0D9488", linewidth=1.5, linestyle="--", label="DCTG-CausalNet Forecast")
    ax.plot(cyc, yp_phys, color="#94A3B8", linewidth=1.2, linestyle="-.", label="Physics Prior (+50)")

    ax.set_xlabel("Target Cycle Index (t + 50)")
    ax.set_ylabel("State of Health (% SOH)")
    ax.set_title(
        f"D. Online ACI Tracking on Unseen Knee-Point Cell\n"
        f"({knee_trace['cell_id']} | {knee_trace['chemistry']})"
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", out_path)


def plot_ood_cross_chemistry(ood_res: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)
    fig.suptitle(
        "Moat 2: Cross-Chemistry Out-Of-Domain Stress Test (Train: NMC/NCA/LCO/NMC_LCO → Unseen LFP 3.2V Plateau)\n"
        "Laya-v2 Mahalanobis Epistemic Abstention vs Few-Shot Domain Adaptation & Online ACI Recovery",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    gate = ood_res["laya_v2_ood_gate"]
    unguard = ood_res["unguarded_ml_zero_shot_lfp"]
    fs = pd.DataFrame(ood_res["few_shot_adaptation"])

    # -------------------------------------------------------------------------
    # Panel A: Mahalanobis OOD Distance Distribution (In-Domain 4 Chem vs Unseen LFP)
    # -------------------------------------------------------------------------
    ax = axes[0]
    d_in = np.asarray(ood_res["ood_distance_samples"]["indomain_sample"])
    d_ood = np.asarray(ood_res["ood_distance_samples"]["lfp_ood_sample"])
    thresh = gate["mahalanobis_threshold"]

    bins = np.linspace(0, max(12.0, float(np.quantile(d_ood, 0.99)) + 1.0), 42)
    ax.hist(d_in, bins=bins, density=True, alpha=0.70, color="#2563EB",
            label=f"Held-Out In-Domain 4-Chem\n(FP Abstain = {gate['indomain_false_abstention_rate']*100:.2f}%)")
    ax.hist(d_ood, bins=bins, density=True, alpha=0.72, color="#DC2626",
            label=f"Unseen OOD LFP (64,905 cyc)\n(ABSTAIN_AND_PROBE = {gate['lfp_abstain_and_probe_rate']*100:.1f}%)")
    ax.axvline(thresh, color="#0F172A", linestyle="--", linewidth=1.8, label=f"Laya-v2 Gate (τ = {thresh:.2f})")
    ax.set_xlabel("Thermodynamic Voltage-ICA Mahalanobis Distance")
    ax.set_ylabel("Density")
    ax.set_title("A. Laya-v2 Zero-Shot OOD Epistemic Detection")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # -------------------------------------------------------------------------
    # Panel B: Zero-Shot Catastrophe vs Few-Shot Domain Adaptation Error Collapse
    # -------------------------------------------------------------------------
    ax = axes[1]
    ks = [0] + fs["k_probed_lfp_cells"].tolist()
    maes = [unguard["cell_weighted_mae"] * 100.0] + (fs["cell_weighted_mae_mean"] * 100.0).tolist()
    stds = [0.0] + (fs["cell_weighted_mae_std"] * 100.0).tolist()

    colors = ["#DC2626"] + ["#0D9488"] * len(fs)
    xpos = np.arange(len(ks))
    bars = ax.bar(xpos, maes, yerr=stds, capsize=4, color=colors, alpha=0.88, width=0.58)
    ax.set_xticks(xpos)
    ax.set_xticklabels(["0-Shot\n(Unguarded ML)"] + [f"{k}-Shot\nLFP Probed" for k in fs["k_probed_lfp_cells"]])
    ax.set_ylabel("Unseen LFP Cell-Weighted MAE (% SOH)")
    ax.set_ylim(0, max(maes) * 1.24)
    ax.set_title("B. Error Collapse Under Few-Shot Active Probing")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for b, m, sd in zip(bars, maes, stds):
        ax.text(
            b.get_x() + b.get_width() / 2,
            m + sd + max(maes) * 0.025,
            f"{m:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )

    # Annotate relative reduction from 0-shot to 3-shot
    m3 = float(fs.loc[fs["k_probed_lfp_cells"] == 3, "cell_weighted_mae_mean"].iloc[0]) * 100.0
    s3 = float(fs.loc[fs["k_probed_lfp_cells"] == 3, "cell_weighted_mae_std"].iloc[0]) * 100.0
    red = (maes[0] - m3) / max(maes[0], 1e-6) * 100.0
    ax.annotate(
        f"−{red:.0f}% MAE\nwith just 3 cells!",
        xy=(3.0, m3 + s3 + 0.95),
        xytext=(2.35, maes[0] * 0.68),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.6),
        fontsize=8.8,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDFA", edgecolor="#5EEAD4"),
    )

    # -------------------------------------------------------------------------
    # Panel C: Conformal Coverage Recovery (Static Split vs Online ACI)
    # -------------------------------------------------------------------------
    ax = axes[2]
    cov_sp = [unguard["conformal_coverage"] * 100.0] + (fs["split_conformal_coverage"] * 100.0).tolist()
    cov_aci = [unguard["conformal_coverage"] * 100.0] + (fs["online_aci_coverage"] * 100.0).tolist()

    ax.plot(xpos, cov_sp, "o-", color="#2563EB", linewidth=2.0, markersize=6.5, label="Few-Shot Split Conformal")
    ax.plot(xpos, cov_aci, "s-", color="#0D9488", linewidth=2.2, markersize=6.5, label="Few-Shot + Online ACI")
    ax.axhline(90.0, color="#0F172A", linestyle="--", linewidth=1.2, label="Nominal Target (90%)")
    ax.axhline(85.0, color="#DC2626", linestyle=":", linewidth=1.3, label="Laya-v2 Min Gate (85%)")

    for xi, cs, ca in zip(xpos, cov_sp, cov_aci):
        if xi == 0:
            ax.text(
                xi + 0.05, cs - 4.5, f"Silent Collapse!\n({cs:.1f}%)",
                ha="left", va="top", fontsize=8.0, fontweight="bold", color="#B91C1C"
            )
        elif xi == len(xpos) - 1:
            ax.text(xi, cs + 2.5, f"{cs:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1D4ED8")
            ax.text(xi, ca - 3.8, f"{ca:.1f}%", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#0F766E")
        else:
            ax.text(xi, ca + 2.6, f"{ca:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E")

    ax.set_xticks(xpos)
    ax.set_xticklabels(["0-Shot\n(Unguarded)"] + [f"{k}-Shot" for k in fs["k_probed_lfp_cells"]])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Empirical Coverage on Unseen LFP Cells (%)")
    ax.set_title("C. Conformal Coverage Recovery (≥90% Target)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", out_path)


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data" / "consolidated"
    exp_dir = ROOT / "artifacts" / "experiments"
    fig_dir = ROOT / "artifacts" / "figures"
    exp_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if "--plots-only" in sys.argv:
        cache_path = exp_dir / "moat2_plot_cache.json"
        with open(cache_path, "r", encoding="utf-8") as f:
            c = json.load(f)
        plot_sota_benchmarks(
            c["a1"], c["a2"], c["task_b_97"], c["task_b_70"], c["knee_trace"],
            fig_dir / "moat2_sota_benchmarks.png",
        )
        plot_ood_cross_chemistry(c["task_c"], fig_dir / "moat2_ood_cross_chemistry.png")
        return

    logger.info("Loading consolidated multi-chemistry Parquet lakehouse...")
    cycles_df = pd.read_parquet(data_dir / "cycles.parquet")
    elf_df = pd.read_parquet(data_dir / "early_life_features.parquet")

    logger.info(
        "Loaded %d cycles across %d cells (%d chemistries, %d labs).",
        len(cycles_df),
        cycles_df["cell_id"].nunique(),
        cycles_df["chemistry"].nunique(),
        cycles_df["source_dataset"].nunique(),
    )

    # 1. Strict Stratified Cell-Disjoint Split
    train_cells, cal_cells, test_cells = stratified_cell_split(cycles_df, seed=42)
    disjoint_ok, overlaps = check_cell_disjoint(train_cells, cal_cells, test_cells)
    assert disjoint_ok, f"Cell disjointness failed: {overlaps}"
    logger.info(
        "Cell-Disjoint Split verified (0 overlaps): Train=%d | Cal=%d | Test=%d cells",
        len(train_cells),
        len(cal_cells),
        len(test_cells),
    )

    # 2. Strictly Causal Feature Engineering
    logger.info("Building strictly causal electrochemical & multi-scale trajectory features...")
    feat_df = build_causal_cycle_features(cycles_df, horizon=50)

    # 3. Task A1 & A2
    a1_res, a2_res, knee_trace = run_task_a(feat_df, train_cells, cal_cells, test_cells, horizon=50)

    # 4. Task B (Early-Life Cycle Life Prediction from First 50 Cycles)
    logger.info("=== Running Task B: Early-Life Cycle Life Prediction (First 50 Cycles) ===")
    elf_all97 = prepare_early_life_dataframe(elf_df)
    elf_strict70 = elf_all97[elf_all97["eol_source"] == "observed_soh80"].copy().reset_index(drop=True)
    task_b_97 = run_early_life_cv_benchmark(elf_all97, track_name="All97_MultiProtocol", n_splits=5, alpha=0.10, seed=42)
    task_b_70 = run_early_life_cv_benchmark(elf_strict70, track_name="Strict70_SOH80", n_splits=5, alpha=0.10, seed=42)

    # 5. Task C (Hard Out-Of-Domain Cross-Chemistry Stress Test: Hold out ALL 18 LFP Cells)
    logger.info("=== Running Task C: Cross-Chemistry OOD Stress Test (Unseen LFP) ===")
    task_c_res = run_cross_chemistry_ood_stress_test(feat_df, few_shot_ks=(1, 2, 3, 5), seeds=(42, 101, 202), alpha=0.10)

    # 6. Save Verified JSON Artifacts
    # Strip large raw distance samples from top-level summary? Keep compact samples (<8k floats) or summary stats.
    summary_payload: Dict[str, Any] = {
        "metadata": {
            "total_cycles": int(len(cycles_df)),
            "total_cells": int(cycles_df["cell_id"].nunique()),
            "chemistries": sorted(cycles_df["chemistry"].unique().tolist()),
            "labs": sorted(cycles_df["source_dataset"].unique().tolist()),
            "split_integrity": {
                "zero_leakage_cell_disjoint": disjoint_ok,
                "overlaps": overlaps,
                "n_train_cells": len(train_cells),
                "n_cal_cells": len(cal_cells),
                "n_test_cells": len(test_cells),
                "train_cells": train_cells,
                "cal_cells": cal_cells,
                "test_cells": test_cells,
            },
            "runtime_seconds": round(time.perf_counter() - t0, 2),
        },
        "task_a1_diagnostic_soh": a1_res,
        "task_a2_horizon50_forecast": a2_res,
        "task_a2_knee_cell_aci_trace": {
            k: v for k, v in knee_trace.items() if k in ("cell_id", "chemistry", "source_dataset", "static_homosc_cov", "aci_cov")
        },
        "task_b_early_life_all97": {k: v for k, v in task_b_97.items() if k != "parity_records"},
        "task_b_early_life_strict70_soh80": {k: v for k, v in task_b_70.items() if k != "parity_records"},
        "task_c_cross_chemistry_ood_lfp": {k: v for k, v in task_c_res.items() if k != "ood_distance_samples"},
    }

    json_path = exp_dir / "moat2_ml_benchmarks.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    logger.info("Saved verified benchmark JSON: %s", json_path)

    cache_path = exp_dir / "moat2_plot_cache.json"
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "a1": a1_res,
                "a2": a2_res,
                "task_b_97": task_b_97,
                "task_b_70": task_b_70,
                "knee_trace": knee_trace,
                "task_c": task_c_res,
            },
            f,
        )

    # 7. Generate Publication Figures
    plot_sota_benchmarks(
        a1_res, a2_res, task_b_97, task_b_70, knee_trace, fig_dir / "moat2_sota_benchmarks.png"
    )
    plot_ood_cross_chemistry(task_c_res, fig_dir / "moat2_ood_cross_chemistry.png")

    # 8. Print Crisp Console Scorecard
    print("\n" + "=" * 92)
    print("MOAT 2 BENCHMARK SCORECARD (STRICT CELL-DISJOINT, LAYA-V2 AUDITED)")
    print("=" * 92)
    for title, res in [("TASK A1: DIAGNOSTIC SOH (NO CAPACITY COUNTER)", a1_res), ("TASK A2: +50-CYCLE HORIZON FORECAST", a2_res)]:
        print(f"\n--- {title} ---")
        print(f"{'Model':30s} | {'CW-MAE':>8s} | {'Improv':>7s} | {'Cov':>6s} | {'Width':>7s} | {'Abst':>6s} | {'Laya-v2'}")
        print("-" * 92)
        for mname, mres in res["models"].items():
            m = mres["metrics"]
            imp = m.get("relative_mae_improvement", 0.0) * 100.0
            verdict = "PASS" if mres["passed_all_laya_gates"] else f"FAIL ({'; '.join(mres['refusal_reasons'][:2])})"
            print(
                f"{mname:30s} | {m['cell_weighted_mae']*100:7.3f}% | {imp:+6.1f}% | "
                f"{m['marginal_coverage']*100:5.1f}% | {m['mean_interval_width']*100:6.2f}% | "
                f"{m['abstention_rate']*100:5.2f}% | {verdict}"
            )

    for title, tb in [("TASK B1: EARLY-LIFE EOL (ALL 97 CELLS)", task_b_97), ("TASK B2: EARLY-LIFE EOL (STRICT 70 SOH80 CELLS)", task_b_70)]:
        print(f"\n--- {title} ---")
        print(f"{'Model':30s} | {'MAPE':>7s} | {'RMSE(c)':>8s} | {'logRMSE':>7s} | {'R2(log)':>7s} | {'Cov':>6s} | {'Laya-v2'}")
        print("-" * 92)
        for mname, m in tb["models"].items():
            verdict = "PASS" if m["laya_passed"] else f"FAIL ({'; '.join(m['laya_audit']['refusal_reasons'][:2])})"
            print(
                f"{mname:30s} | {m['mape_pct']:6.2f}% | {m['rmse_cycles']:8.1f} | "
                f"{m['log10_rmse']:7.4f} | {m['r2_log10']:7.4f} | {m['conformal_coverage']*100:5.1f}% | {verdict}"
            )

    print("\n--- TASK C: HARD OOD CROSS-CHEMISTRY (UNSEEN LFP, 18 CELLS / 64,905 CYCLES) ---")
    u = task_c_res["unguarded_ml_zero_shot_lfp"]
    g = task_c_res["laya_v2_ood_gate"]
    print(f"Unguarded ML (0-shot LFP): CW-MAE={u['cell_weighted_mae']*100:.2f}%, RMSE={u['cell_weighted_rmse']*100:.2f}%, Cov={u['conformal_coverage']*100:.1f}%")
    print(f"Laya-v2 OOD Gate         : LFP ABSTAIN_AND_PROBE={g['lfp_abstain_and_probe_rate']*100:.2f}% | In-Domain FP={g['indomain_false_abstention_rate']*100:.3f}% (thresh={g['mahalanobis_threshold']:.2f})")
    for row in task_c_res["few_shot_adaptation"]:
        print(
            f"  Few-Shot k={row['k_probed_lfp_cells']} probed -> {row['n_unseen_lfp_test_cells']} unseen LFP: "
            f"CW-MAE={row['cell_weighted_mae_mean']*100:.2f}% ± {row['cell_weighted_mae_std']*100:.2f}% | "
            f"SplitCov={row['split_conformal_coverage']*100:.1f}% | Online-ACI Cov={row['online_aci_coverage']*100:.1f}% (W={row['online_aci_width']*100:.2f}%)"
        )
    print("=" * 92)
    logger.info("Total runtime: %.2f s", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
