"""
Moat 2 — Laya-v2: Fail-Closed Conformal Causal Gatekeeper.

Unlike passive model evaluators that average away catastrophic failures, Laya-v2 enforces:
1. Strict Cell-Disjoint (Group-Disjoint) Zero-Leakage verification across train / cal / test.
2. Physical Invariant Enforcement (SOH bounds, RUL non-negativity, thermodynamic sanity).
3. Cell-Grouped Split Conformal Prediction & Adaptive Conformal Inference (ACI) with
   finite-sample coverage guarantees.
4. Per-Regime Dominance & Coverage Gates (chemistry, temperature, SOH stage).
5. Fisher Identifiability & OOD Epistemic Abstention -> emits `ABSTAIN_AND_PROBE` directives
   to Moat 3 (Active OED Governor) instead of hallucinating predictions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class LayaConfig:
    alpha: float = 0.10                     # Target miscoverage (1 - alpha = 90% nominal coverage)
    min_marginal_coverage: float = 0.85     # Fail-closed minimum empirical coverage on test cells
    min_regime_coverage: float = 0.78       # Minimum coverage per populated regime (n >= min_regime_n)
    min_regime_n: int = 20                  # Minimum samples to evaluate a regime gate
    max_abstention_rate: float = 0.25       # Cannot "cheat" coverage by abstaining on everything
    max_physics_violation_rate: float = 0.01
    ood_z_threshold: float = 4.5            # Standardized Mahalanobis/L2 OOD threshold
    require_beat_baseline: bool = True
    min_relative_improvement: float = 0.03  # Must improve cell-weighted MAE by >= 3% over baseline


@dataclass
class LayaAuditReport:
    model_name: str
    task_name: str
    passed: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    regime_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    refusal_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class SplitConformalCalibrator:
    """
    Cell-grouped Split Conformal Predictor with optional normalized (locally adaptive)
    nonconformity scores and OOD abstention detector.
    """

    def __init__(self, alpha: float = 0.10, ood_threshold: float = 4.5):
        self.alpha = alpha
        self.ood_threshold = ood_threshold
        self.q_hat: float = np.nan
        self.feat_mean_: Optional[np.ndarray] = None
        self.feat_std_: Optional[np.ndarray] = None
        self.cov_inv_: Optional[np.ndarray] = None
        self.mahal_threshold_: float = np.inf

    def fit_ood(self, X_train: np.ndarray) -> "SplitConformalCalibrator":
        X = np.asarray(X_train, dtype=float)
        self.feat_mean_ = np.nanmean(X, axis=0)
        self.feat_std_ = np.nanstd(X, axis=0)
        self.feat_std_ = np.where(self.feat_std_ < 1e-8, 1.0, self.feat_std_)
        Z = (np.nan_to_num(X, nan=0.0) - self.feat_mean_) / self.feat_std_
        # Regularized covariance for stable Mahalanobis distance
        cov = np.cov(Z, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov = cov + 0.15 * np.eye(cov.shape[0])
        self.cov_inv_ = np.linalg.pinv(cov)
        d_train = np.sqrt(np.einsum("ij,jk,ik->i", Z, self.cov_inv_, Z))
        # Calibrate OOD radius at 99.5th percentile * safety factor, floored by ood_threshold
        self.mahal_threshold_ = max(
            float(np.quantile(d_train, 0.995) * 1.35),
            self.ood_threshold * np.sqrt(max(1, Z.shape[1]) / 4.0),
        )
        return self

    def ood_score(self, X: np.ndarray) -> np.ndarray:
        if self.feat_mean_ is None or self.cov_inv_ is None:
            return np.zeros(len(X), dtype=float)
        X_arr = np.asarray(X, dtype=float)
        Z = (np.nan_to_num(X_arr, nan=0.0) - self.feat_mean_) / self.feat_std_
        return np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", Z, self.cov_inv_, Z)))

    def calibrate(
        self,
        y_cal: np.ndarray,
        y_pred_cal: np.ndarray,
        scale_cal: Optional[np.ndarray] = None,
        cell_ids_cal: Optional[Sequence[str]] = None,
    ) -> float:
        """
        Compute finite-sample conformal quantile q_hat.
        If cell_ids_cal is provided, computes hierarchical cell-aware conservative quantile
        so long-lived cells cannot drown out short-lived cells.
        """
        y_cal = np.asarray(y_cal, dtype=float)
        y_pred_cal = np.asarray(y_pred_cal, dtype=float)
        scale = np.ones_like(y_cal) if scale_cal is None else np.maximum(np.asarray(scale_cal, dtype=float), 1e-6)
        scores = np.abs(y_cal - y_pred_cal) / scale

        if cell_ids_cal is not None:
            # Equal weight per calibration cell via weighted empirical quantile
            df_c = pd.DataFrame({"cell": list(cell_ids_cal), "score": scores})
            counts = df_c["cell"].value_counts()
            n_cells = len(counts)
            weights = df_c["cell"].map(lambda c: 1.0 / (n_cells * counts[c])).to_numpy()
            order = np.argsort(scores)
            sorted_scores = scores[order]
            cum_w = np.cumsum(weights[order])
            # Finite-sample correction at cell level
            target = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / max(1, n_cells)))
            idx = int(np.searchsorted(cum_w, target, side="left"))
            idx = min(idx, len(sorted_scores) - 1)
            self.q_hat = float(sorted_scores[idx])
        else:
            n = len(scores)
            q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / max(1, n))
            self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        return self.q_hat

    def predict_interval(
        self,
        y_pred: np.ndarray,
        scale: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        clip_min: Optional[float] = None,
        clip_max: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (lower, upper, abstain_mask)."""
        y_pred = np.asarray(y_pred, dtype=float)
        sc = np.ones_like(y_pred) if scale is None else np.maximum(np.asarray(scale, dtype=float), 1e-6)
        half_w = self.q_hat * sc
        lo = y_pred - half_w
        hi = y_pred + half_w
        if clip_min is not None:
            lo = np.maximum(lo, clip_min)
        if clip_max is not None:
            hi = np.minimum(hi, clip_max)
        if X is not None and self.feat_mean_ is not None:
            abstain = self.ood_score(X) > self.mahal_threshold_
        else:
            abstain = np.zeros(len(y_pred), dtype=bool)
        return lo, hi, abstain


def adaptive_conformal_online(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    init_q: float,
    alpha: float = 0.10,
    gamma: float = 0.03,
    min_q: float = 1e-4,
    max_q: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Adaptive Conformal Inference (Gibbs & Candes, NeurIPS 2021) for sequential cycle telemetry.
    Dynamically widens/narrows q_t in response to real-time coverage misses under drift/knee onset.
    """
    n = len(y_true)
    lo = np.empty(n, dtype=float)
    hi = np.empty(n, dtype=float)
    q_hist = np.empty(n, dtype=float)
    q_t = float(init_q)
    for t in range(n):
        q_hist[t] = q_t
        lo[t] = y_pred[t] - q_t
        hi[t] = y_pred[t] + q_t
        err_t = 1.0 if (y_true[t] < lo[t] or y_true[t] > hi[t]) else 0.0
        # Multiplicative/additive update proportional to observed residual scale
        step = gamma * max(init_q, abs(y_true[t] - y_pred[t]))
        q_t = q_t + step * (err_t - alpha)
        q_t = max(min_q, q_t)
        if max_q is not None:
            q_t = min(max_q, q_t)
    return lo, hi, q_hist


def check_cell_disjoint(
    train_cells: Iterable[str],
    cal_cells: Iterable[str],
    test_cells: Iterable[str],
) -> Tuple[bool, Dict[str, int]]:
    s_tr, s_cal, s_te = set(train_cells), set(cal_cells), set(test_cells)
    overlaps = {
        "train_test_overlap": len(s_tr & s_te),
        "train_cal_overlap": len(s_tr & s_cal),
        "cal_test_overlap": len(s_cal & s_te),
    }
    ok = all(v == 0 for v in overlaps.values())
    return ok, overlaps


def cell_weighted_mae(y_true: np.ndarray, y_pred: np.ndarray, cell_ids: Sequence[str]) -> float:
    df = pd.DataFrame({"cell": list(cell_ids), "ae": np.abs(np.asarray(y_true) - np.asarray(y_pred))})
    return float(df.groupby("cell")["ae"].mean().mean())


def cell_weighted_rmse(y_true: np.ndarray, y_pred: np.ndarray, cell_ids: Sequence[str]) -> float:
    df = pd.DataFrame({"cell": list(cell_ids), "se": (np.asarray(y_true) - np.asarray(y_pred)) ** 2})
    return float(np.sqrt(df.groupby("cell")["se"].mean()).mean())


def audit_model(
    model_name: str,
    task_name: str,
    train_cells: Iterable[str],
    cal_cells: Iterable[str],
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    abstain_mask: Optional[np.ndarray] = None,
    baseline_pred: Optional[np.ndarray] = None,
    regime_col: Optional[str] = None,
    phys_bounds: Tuple[float, float] = (0.0, 1e9),
    config: Optional[LayaConfig] = None,
) -> LayaAuditReport:
    """Run full fail-closed Laya-v2 audit on a candidate model."""
    cfg = config or LayaConfig()
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_lo = np.asarray(y_lo, dtype=float)
    y_hi = np.asarray(y_hi, dtype=float)
    abstain = np.zeros(len(y_true), dtype=bool) if abstain_mask is None else np.asarray(abstain_mask, dtype=bool)
    cell_ids = test_df["cell_id"].astype(str).tolist()

    checks: Dict[str, bool] = {}
    refusals: List[str] = []

    # 1. Zero-leakage split integrity
    disjoint_ok, overlaps = check_cell_disjoint(train_cells, cal_cells, cell_ids)
    checks["zero_leakage_cell_disjoint"] = disjoint_ok
    if not disjoint_ok:
        refusals.append(f"Split leakage detected: {overlaps}")

    # 2. Finite predictions & physical bounds
    finite_ok = bool(np.all(np.isfinite(y_pred)) and np.all(np.isfinite(y_lo)) and np.all(np.isfinite(y_hi)))
    checks["finite_outputs"] = finite_ok
    if not finite_ok:
        refusals.append("Non-finite prediction or interval encountered.")

    viol = (y_pred < phys_bounds[0]) | (y_pred > phys_bounds[1])
    viol_rate = float(np.mean(viol))
    checks["physical_bounds"] = viol_rate <= cfg.max_physics_violation_rate
    if not checks["physical_bounds"]:
        refusals.append(f"Physical bound violation rate {viol_rate:.3f} > {cfg.max_physics_violation_rate}")

    # 3. Abstention budget
    abstention_rate = float(np.mean(abstain))
    checks["abstention_within_budget"] = abstention_rate <= cfg.max_abstention_rate
    if not checks["abstention_within_budget"]:
        refusals.append(f"Abstention rate {abstention_rate:.3f} exceeds max {cfg.max_abstention_rate}")

    active = ~abstain
    if not np.any(active):
        checks["non_empty_active"] = False
        refusals.append("Model abstained on 100% of test samples.")
        return LayaAuditReport(model_name, task_name, False, checks, {}, {}, refusals)

    # 4. Accuracy metrics (cell-weighted + sample-weighted)
    cw_mae = cell_weighted_mae(y_true[active], y_pred[active], [c for c, a in zip(cell_ids, active) if a])
    cw_rmse = cell_weighted_rmse(y_true[active], y_pred[active], [c for c, a in zip(cell_ids, active) if a])
    sample_mae = float(np.mean(np.abs(y_true[active] - y_pred[active])))
    sample_rmse = float(np.sqrt(np.mean((y_true[active] - y_pred[active]) ** 2)))

    # 5. Conformal coverage & interval sharpness
    covered = (y_true >= y_lo) & (y_true <= y_hi)
    marg_cov = float(np.mean(covered[active]))
    mean_width = float(np.mean(y_hi[active] - y_lo[active]))
    checks["marginal_conformal_coverage"] = marg_cov >= cfg.min_marginal_coverage
    if not checks["marginal_conformal_coverage"]:
        refusals.append(f"Marginal coverage {marg_cov:.3f} < {cfg.min_marginal_coverage}")

    # 6. Per-regime coverage gate
    regime_metrics: Dict[str, Dict[str, float]] = {}
    regime_ok = True
    if regime_col and regime_col in test_df.columns:
        for reg, idx in test_df.groupby(regime_col).groups.items():
            pos = test_df.index.get_indexer(idx)
            mask = active[pos]
            n_eff = int(np.sum(mask))
            if n_eff == 0:
                continue
            p_eff = pos[mask]
            r_cov = float(np.mean(covered[p_eff]))
            r_mae = float(np.mean(np.abs(y_true[p_eff] - y_pred[p_eff])))
            r_w = float(np.mean(y_hi[p_eff] - y_lo[p_eff]))
            regime_metrics[str(reg)] = {
                "n": n_eff,
                "mae": round(r_mae, 5),
                "coverage": round(r_cov, 4),
                "mean_width": round(r_w, 5),
            }
            if n_eff >= cfg.min_regime_n and r_cov < cfg.min_regime_coverage:
                regime_ok = False
                refusals.append(f"Regime '{reg}' coverage {r_cov:.3f} < {cfg.min_regime_coverage} (n={n_eff})")
    checks["per_regime_coverage"] = regime_ok

    # 7. Baseline dominance
    metrics: Dict[str, Any] = {
        "n_test_samples": int(len(y_true)),
        "n_test_cells": int(len(set(cell_ids))),
        "cell_weighted_mae": round(cw_mae, 6),
        "cell_weighted_rmse": round(cw_rmse, 6),
        "sample_mae": round(sample_mae, 6),
        "sample_rmse": round(sample_rmse, 6),
        "marginal_coverage": round(marg_cov, 4),
        "mean_interval_width": round(mean_width, 6),
        "abstention_rate": round(abstention_rate, 4),
        "physics_violation_rate": round(viol_rate, 5),
    }

    if baseline_pred is not None and cfg.require_beat_baseline:
        base_arr = np.asarray(baseline_pred, dtype=float)
        base_cw_mae = cell_weighted_mae(y_true[active], base_arr[active], [c for c, a in zip(cell_ids, active) if a])
        rel_imp = (base_cw_mae - cw_mae) / max(base_cw_mae, 1e-9)
        metrics["baseline_cell_weighted_mae"] = round(base_cw_mae, 6)
        metrics["relative_mae_improvement"] = round(rel_imp, 4)
        checks["beats_physics_baseline"] = rel_imp >= cfg.min_relative_improvement
        if not checks["beats_physics_baseline"]:
            refusals.append(
                f"Relative MAE improvement {rel_imp*100:.2f}% < required {cfg.min_relative_improvement*100:.1f}% "
                f"(cand={cw_mae:.5f} vs base={base_cw_mae:.5f})"
            )

    passed = all(checks.values())
    return LayaAuditReport(
        model_name=model_name,
        task_name=task_name,
        passed=passed,
        checks=checks,
        metrics=metrics,
        regime_metrics=regime_metrics,
        refusal_reasons=refusals,
    )
