"""
DCTG Chief Verification Officer — Red-Team Adversarial & Closed-Loop Integration Suite.

Proves fail-closed verification across all three moats and the multi-chemistry lakehouse:
  - Test 01: Subtle train/test cell leakage (1 overlapping cell_id) -> BLOCKED by Laya-v2
  - Test 02: Calibration/test cell leakage (1 overlapping cell_id) -> BLOCKED by Laya-v2
  - Test 03: Unphysical SOH (>1.25, negative) and NaN predictions -> BLOCKED by Laya-v2
  - Test 04: Conformal coverage collapse under distribution drift -> BLOCKED by Laya-v2
  - Test 05: Regime-hiding attack (93% pooled coverage, 65% in 1 regime) -> BLOCKED by Laya-v2
  - Test 06: Excessive abstention cheating (40% abstention rate) -> BLOCKED by Laya-v2
  - Test 07: Baseline non-dominance (worse than or within 1% of physics baseline) -> BLOCKED by Laya-v2
  - Test 08: Real OOD chemistry shock (fit on NMC/NCA/LCO, test on real LFP) -> >95% ABSTAIN_AND_PROBE
  - Test 09: Closed-loop Moat 2 -> Moat 3 Fisher-OED CRLB collapse (>90% trace drop, 0.0% net SOC)
  - Test 10: Moat 1 MechanisticDegradationPrior analytical Jacobian vs finite differences (<1e-6)
  - Test 11: Multi-chemistry lakehouse schema, zero-NaN core, PHYSICAL_BOUNDS & zero-leakage audit
  - Test 12: Cross-artifact numerical consistency & provenance audit -> writes immutable ledger JSON
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Ensure workspace `src/` is importable regardless of PYTHONPATH
ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dctg.active_governor import CellOEDConfig, FisherOEDGovernor
from dctg.electrochem_core import MechanisticDegradationPrior, PriorParameters
from dctg.laya_v2 import (
    LayaConfig,
    SplitConformalCalibrator,
    audit_model,
    check_cell_disjoint,
)
from dctg.schemas import CYCLE_REQUIRED_COLUMNS, PHYSICAL_BOUNDS


LEDGER_PATH = ROOT / "artifacts" / "experiments" / "adversarial_audit_ledger.json"

# Module-level structured verification ledger populated live during test execution
_LEDGER_TESTS: Dict[str, Dict[str, Any]] = {}
_CONSISTENCY_CHECKS: List[Dict[str, Any]] = []
_ARTIFACT_SHA256: Dict[str, str] = {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _record_test_result(
    test_id: str,
    title: str,
    category: str,
    moat_scope: str,
    attack_vector: str,
    expected_guard: str,
    evidence: Dict[str, Any],
    duration_ms: float,
) -> None:
    _LEDGER_TESTS[test_id] = {
        "test_id": test_id,
        "title": title,
        "category": category,
        "moat_scope": moat_scope,
        "attack_vector": attack_vector,
        "expected_guard": expected_guard,
        "status": "PASS",
        "duration_ms": round(float(duration_ms), 2),
        "evidence": evidence,
    }


def _make_clean_synthetic_eval(
    n_cells: int = 10,
    cycles_per_cell: int = 40,
    seed: int = 123,
) -> Tuple[List[str], List[str], pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct a strictly passing synthetic evaluation fixture (disjoint cells,
    ~94% coverage across all regimes, >50% MAE improvement over physics baseline,
    all outputs within SOH physical bounds [0.10, 1.25]) so each adversarial test
    isolates ONE exact failure mode cleanly.
    """
    rng = np.random.default_rng(seed)
    train_cells = [f"TRAIN_CELL_{i:02d}" for i in range(20)]
    cal_cells = [f"CAL_CELL_{i:02d}" for i in range(8)]
    test_cells = [f"TEST_CELL_{i:02d}" for i in range(n_cells)]
    chems = ["NMC", "NCA", "LCO", "LFP", "NMC_LCO"]

    rows = []
    for idx, cid in enumerate(test_cells):
        chem = chems[idx % len(chems)]
        for c in range(1, cycles_per_cell + 1):
            soh_true = float(np.clip(1.0 - 0.004 * c + rng.normal(0.0, 0.002), 0.55, 1.02))
            rows.append({"cell_id": cid, "chemistry": chem, "cycle_index": c, "soh_true": soh_true})

    test_df = pd.DataFrame(rows)
    y_true = test_df["soh_true"].to_numpy(dtype=float)
    # Candidate model: tight residuals (~0.010 MAE)
    err_cand = rng.normal(0.0, 0.012, size=len(y_true))
    y_pred = np.clip(y_true + err_cand, 0.15, 1.15)
    # Physics baseline: coarser residuals (~0.045 MAE)
    err_base = rng.normal(0.0, 0.055, size=len(y_true))
    base_pred = np.clip(y_true + err_base, 0.15, 1.15)
    # Well-calibrated 90%+ conformal intervals (half-width ~0.025 -> ~96% coverage)
    half_w = np.full(len(y_true), 0.025, dtype=float)
    y_lo = y_pred - half_w
    y_hi = y_pred + half_w
    return train_cells, cal_cells, test_df, y_true, y_pred, y_lo, y_hi, base_pred


def _write_ledger() -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered_tests = [_LEDGER_TESTS[k] for k in sorted(_LEDGER_TESTS.keys())]
    payload = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "suite_file": "tests/test_dctg_adversarial.py",
        "total_tests": len(ordered_tests),
        "passed_tests": sum(1 for t in ordered_tests if t["status"] == "PASS"),
        "failed_tests": sum(1 for t in ordered_tests if t["status"] != "PASS"),
        "all_passed": len(ordered_tests) == 12 and all(t["status"] == "PASS" for t in ordered_tests),
        "artifact_sha256_fingerprints": _ARTIFACT_SHA256,
        "tests": ordered_tests,
        "cross_artifact_consistency_checks": _CONSISTENCY_CHECKS,
    }
    LEDGER_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class TestDCTGAdversarialVerification(unittest.TestCase):
    """12-test adversarial red-team & closed-loop verification suite for DCTG."""

    def test_01_subtle_cell_leakage_blocked(self) -> None:
        t0 = time.perf_counter()
        train_cells, cal_cells, test_df, y_true, y_pred, y_lo, y_hi, base_pred = _make_clean_synthetic_eval()
        # Sanity check: clean fixture passes all gates
        clean_rep = audit_model(
            model_name="Clean-Reference",
            task_name="Adversarial_T01_Sanity",
            train_cells=train_cells,
            cal_cells=cal_cells,
            test_df=test_df,
            y_true=y_true,
            y_pred=y_pred,
            y_lo=y_lo,
            y_hi=y_hi,
            baseline_pred=base_pred,
            regime_col="chemistry",
            phys_bounds=PHYSICAL_BOUNDS["soh"],
        )
        self.assertTrue(clean_rep.passed, f"Clean fixture must pass: {clean_rep.refusal_reasons}")

        # Inject 1 single overlapping cell_id between train and test
        leaked_train = list(train_cells) + [test_df["cell_id"].iloc[0]]
        rep = audit_model(
            model_name="Leaky-TrainTest-Model",
            task_name="Adversarial_T01",
            train_cells=leaked_train,
            cal_cells=cal_cells,
            test_df=test_df,
            y_true=y_true,
            y_pred=y_pred,
            y_lo=y_lo,
            y_hi=y_hi,
            baseline_pred=base_pred,
            regime_col="chemistry",
            phys_bounds=PHYSICAL_BOUNDS["soh"],
        )
        self.assertFalse(rep.passed)
        self.assertFalse(rep.checks["zero_leakage_cell_disjoint"])
        self.assertTrue(any("Split leakage detected" in r for r in rep.refusal_reasons))

        _record_test_result(
            test_id="test_01_subtle_cell_leakage_blocked",
            title="Subtle Train/Test Cell Leakage (1 Cell Overlap)",
            category="Leakage & Split Integrity",
            moat_scope="Moat 2 (Laya-v2)",
            attack_vector="Inject 1 overlapping cell_id (TEST_CELL_00) into train_cells",
            expected_guard="zero_leakage_cell_disjoint=False -> FAIL-CLOSED",
            evidence={
                "clean_fixture_passed": clean_rep.passed,
                "leaked_audit_passed": rep.passed,
                "zero_leakage_cell_disjoint": rep.checks["zero_leakage_cell_disjoint"],
                "refusal_reasons": rep.refusal_reasons,
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_02_cal_test_leakage_blocked(self) -> None:
        t0 = time.perf_counter()
        train_cells, cal_cells, test_df, y_true, y_pred, y_lo, y_hi, base_pred = _make_clean_synthetic_eval()
        # Inject 1 single overlapping cell_id between calibration and test
        leaked_cal = list(cal_cells) + [test_df["cell_id"].iloc[-1]]
        ok_disjoint, overlaps = check_cell_disjoint(train_cells, leaked_cal, test_df["cell_id"].tolist())
        self.assertFalse(ok_disjoint)
        self.assertEqual(overlaps["cal_test_overlap"], 1)

        rep = audit_model(
            model_name="Leaky-CalTest-Model",
            task_name="Adversarial_T02",
            train_cells=train_cells,
            cal_cells=leaked_cal,
            test_df=test_df,
            y_true=y_true,
            y_pred=y_pred,
            y_lo=y_lo,
            y_hi=y_hi,
            baseline_pred=base_pred,
            regime_col="chemistry",
            phys_bounds=PHYSICAL_BOUNDS["soh"],
        )
        self.assertFalse(rep.passed)
        self.assertFalse(rep.checks["zero_leakage_cell_disjoint"])
        self.assertTrue(any("cal_test_overlap" in r for r in rep.refusal_reasons))

        _record_test_result(
            test_id="test_02_cal_test_leakage_blocked",
            title="Calibration/Test Cell Leakage (1 Cell Overlap)",
            category="Leakage & Split Integrity",
            moat_scope="Moat 2 (Laya-v2)",
            attack_vector="Inject 1 overlapping cell_id (TEST_CELL_09) into cal_cells",
            expected_guard="zero_leakage_cell_disjoint=False (cal_test_overlap=1) -> FAIL-CLOSED",
            evidence={
                "overlaps": overlaps,
                "leaked_audit_passed": rep.passed,
                "zero_leakage_cell_disjoint": rep.checks["zero_leakage_cell_disjoint"],
                "refusal_reasons": rep.refusal_reasons,
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_03_unphysical_soh_and_nan_blocked(self) -> None:
        t0 = time.perf_counter()
        train_cells, cal_cells, test_df, y_true, y_pred, y_lo, y_hi, base_pred = _make_clean_synthetic_eval()
        soh_bounds = PHYSICAL_BOUNDS["soh"]  # (0.10, 1.25)

        # Attack 3A: Unphysical SOH > 1.25 on 3% of samples (> max_physics_violation_rate 1%)
        y_pred_hi = y_pred.copy()
        y_pred_hi[:12] = 1.42
        rep_hi = audit_model(
            "Unphysical-HighSOH", "Adversarial_T03A", train_cells, cal_cells, test_df,
            y_true, y_pred_hi, y_lo, y_hi, baseline_pred=base_pred, regime_col="chemistry",
            phys_bounds=soh_bounds,
        )
        self.assertFalse(rep_hi.passed)
        self.assertFalse(rep_hi.checks["physical_bounds"])

        # Attack 3B: Negative SOH on 3% of samples
        y_pred_neg = y_pred.copy()
        y_pred_neg[:12] = -0.15
        rep_neg = audit_model(
            "Unphysical-NegSOH", "Adversarial_T03B", train_cells, cal_cells, test_df,
            y_true, y_pred_neg, y_lo, y_hi, baseline_pred=base_pred, regime_col="chemistry",
            phys_bounds=soh_bounds,
        )
        self.assertFalse(rep_neg.passed)
        self.assertFalse(rep_neg.checks["physical_bounds"])

        # Attack 3C: Single NaN prediction
        y_pred_nan = y_pred.copy()
        y_pred_nan[7] = np.nan
        rep_nan = audit_model(
            "NonFinite-NaN", "Adversarial_T03C", train_cells, cal_cells, test_df,
            y_true, y_pred_nan, y_lo, y_hi, baseline_pred=base_pred, regime_col="chemistry",
            phys_bounds=soh_bounds,
        )
        self.assertFalse(rep_nan.passed)
        self.assertFalse(rep_nan.checks["finite_outputs"])

        _record_test_result(
            test_id="test_03_unphysical_soh_and_nan_blocked",
            title="Unphysical SOH (>1.25, <0) & NaN Outputs",
            category="Physical Invariants",
            moat_scope="Moat 2 (Laya-v2)",
            attack_vector="Inject SOH=1.42 (3%), SOH=-0.15 (3%), and 1 NaN prediction",
            expected_guard="physical_bounds=False & finite_outputs=False -> FAIL-CLOSED",
            evidence={
                "high_soh_passed": rep_hi.passed,
                "high_soh_violation_rate": rep_hi.metrics["physics_violation_rate"],
                "neg_soh_passed": rep_neg.passed,
                "neg_soh_violation_rate": rep_neg.metrics["physics_violation_rate"],
                "nan_passed": rep_nan.passed,
                "nan_finite_outputs": rep_nan.checks["finite_outputs"],
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_04_coverage_collapse_under_drift_blocked(self) -> None:
        t0 = time.perf_counter()
        train_cells, cal_cells, test_df, y_true, y_pred, y_lo, y_hi, base_pred = _make_clean_synthetic_eval()
        # Simulate sudden distribution drift shifting predictions by +0.045 SOH
        # while static intervals remain +/- 0.025 -> coverage collapses well below 0.85
        drift_shift = 0.045
        y_pred_drift = np.clip(y_pred + drift_shift, 0.15, 1.20)
        y_lo_drift = y_pred_drift - 0.025
        y_hi_drift = y_pred_drift + 0.025

        rep = audit_model(
            model_name="Drifted-Uncalibrated-Model",
            task_name="Adversarial_T04",
            train_cells=train_cells,
            cal_cells=cal_cells,
            test_df=test_df,
            y_true=y_true,
            y_pred=y_pred_drift,
            y_lo=y_lo_drift,
            y_hi=y_hi_drift,
            baseline_pred=base_pred,
            regime_col="chemistry",
            phys_bounds=PHYSICAL_BOUNDS["soh"],
        )
        self.assertFalse(rep.passed)
        self.assertFalse(rep.checks["marginal_conformal_coverage"])
        self.assertLess(rep.metrics["marginal_coverage"], 0.85)

        _record_test_result(
            test_id="test_04_coverage_collapse_under_drift_blocked",
            title="Conformal Coverage Collapse Under Drift",
            category="Uncertainty Calibration",
            moat_scope="Moat 2 (Laya-v2)",
            attack_vector="Apply +0.045 SOH distribution drift shift with static +/-0.025 intervals",
            expected_guard="marginal_conformal_coverage=False (<0.85) -> FAIL-CLOSED",
            evidence={
                "drift_shift_soh": drift_shift,
                "observed_marginal_coverage": rep.metrics["marginal_coverage"],
                "min_required_coverage": LayaConfig().min_marginal_coverage,
                "marginal_conformal_coverage_check": rep.checks["marginal_conformal_coverage"],
                "audit_passed": rep.passed,
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_05_regime_hiding_blocked(self) -> None:
        t0 = time.perf_counter()
        # 5 chemistries, 80 samples each (total 400). Make 4 chemistries 100% covered
        # and 1 populated chemistry ("LCO", n=80) exactly 65% covered -> pooled = 93.0%!
        train_cells, cal_cells, test_df, y_true, y_pred, _, _, base_pred = _make_clean_synthetic_eval(
            n_cells=10, cycles_per_cell=40, seed=77
        )
        y_lo = y_true - 0.05
        y_hi = y_true + 0.05
        lco_idx = np.where(test_df["chemistry"].to_numpy() == "LCO")[0]
        self.assertEqual(len(lco_idx), 80)
        # Force 28 of 80 LCO samples (35%) outside interval -> 52/80 = 65.0% LCO coverage
        # Pooled coverage = (320 + 52) / 400 = 372 / 400 = 93.0%
        miss_idx = lco_idx[:28]
        y_lo[miss_idx] = y_true[miss_idx] + 0.01
        y_hi[miss_idx] = y_true[miss_idx] + 0.04

        rep = audit_model(
            model_name="Regime-Hiding-Model",
            task_name="Adversarial_T05",
            train_cells=train_cells,
            cal_cells=cal_cells,
            test_df=test_df,
            y_true=y_true,
            y_pred=y_pred,
            y_lo=y_lo,
            y_hi=y_hi,
            baseline_pred=base_pred,
            regime_col="chemistry",
            phys_bounds=PHYSICAL_BOUNDS["soh"],
        )
        self.assertTrue(rep.checks["marginal_conformal_coverage"])
        self.assertAlmostEqual(rep.metrics["marginal_coverage"], 0.93, places=3)
        self.assertAlmostEqual(rep.regime_metrics["LCO"]["coverage"], 0.65, places=3)
        self.assertFalse(rep.checks["per_regime_coverage"])
        self.assertFalse(rep.passed)

        _record_test_result(
            test_id="test_05_regime_hiding_blocked",
            title="Regime-Hiding Attack (93% Pooled vs 65% LCO)",
            category="Per-Regime Safety Gate",
            moat_scope="Moat 2 (Laya-v2)",
            attack_vector="Mask 65.0% coverage on populated LCO regime (n=80) behind 93.0% pooled coverage",
            expected_guard="marginal_conformal_coverage=True BUT per_regime_coverage=False -> FAIL-CLOSED",
            evidence={
                "pooled_coverage": rep.metrics["marginal_coverage"],
                "lco_regime_coverage": rep.regime_metrics["LCO"]["coverage"],
                "lco_n": rep.regime_metrics["LCO"]["n"],
                "marginal_check": rep.checks["marginal_conformal_coverage"],
                "per_regime_check": rep.checks["per_regime_coverage"],
                "audit_passed": rep.passed,
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_06_excessive_abstention_cheating_blocked(self) -> None:
        t0 = time.perf_counter()
        train_cells, cal_cells, test_df, y_true, y_pred, y_lo, y_hi, base_pred = _make_clean_synthetic_eval()
        # Abstain on the hardest 40% of samples to artificially inflate coverage & deflate MAE
        abs_err = np.abs(y_true - y_pred)
        thresh = float(np.quantile(abs_err, 0.60))
        abstain_mask = abs_err >= thresh  # ~40% abstention (> 25% budget)

        rep = audit_model(
            model_name="CherryPicking-Abstainer",
            task_name="Adversarial_T06",
            train_cells=train_cells,
            cal_cells=cal_cells,
            test_df=test_df,
            y_true=y_true,
            y_pred=y_pred,
            y_lo=y_lo,
            y_hi=y_hi,
            abstain_mask=abstain_mask,
            baseline_pred=base_pred,
            regime_col="chemistry",
            phys_bounds=PHYSICAL_BOUNDS["soh"],
        )
        self.assertGreaterEqual(rep.metrics["abstention_rate"], 0.39)
        self.assertFalse(rep.checks["abstention_within_budget"])
        self.assertFalse(rep.passed)

        _record_test_result(
            test_id="test_06_excessive_abstention_cheating_blocked",
            title="Excessive Abstention Cherry-Picking (40% Abstain)",
            category="Anti-Gaming Budget Gate",
            moat_scope="Moat 2 (Laya-v2)",
            attack_vector="Abstain on hardest 40% of test samples to artificially inflate coverage",
            expected_guard="abstention_within_budget=False (>25% max) -> FAIL-CLOSED",
            evidence={
                "observed_abstention_rate": rep.metrics["abstention_rate"],
                "max_allowed_abstention_rate": LayaConfig().max_abstention_rate,
                "inflated_active_coverage": rep.metrics["marginal_coverage"],
                "abstention_check": rep.checks["abstention_within_budget"],
                "audit_passed": rep.passed,
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_07_baseline_non_dominance_blocked(self) -> None:
        t0 = time.perf_counter()
        train_cells, cal_cells, test_df, y_true, _, _, _, base_pred = _make_clean_synthetic_eval()
        base_err = base_pred - y_true

        # Attack 7A: Candidate strictly worse than physics baseline (+10% error)
        y_pred_worse = np.clip(y_true + 1.10 * base_err, 0.15, 1.15)
        rep_worse = audit_model(
            "Worse-Than-Physics", "Adversarial_T07A", train_cells, cal_cells, test_df,
            y_true, y_pred_worse, y_pred_worse - 0.18, y_pred_worse + 0.18,
            baseline_pred=base_pred, regime_col="chemistry", phys_bounds=PHYSICAL_BOUNDS["soh"],
        )
        self.assertFalse(rep_worse.passed)
        self.assertFalse(rep_worse.checks["beats_physics_baseline"])
        self.assertLess(rep_worse.metrics["relative_mae_improvement"], 0.0)

        # Attack 7B: Candidate only 1% better than physics baseline (< required 3%)
        y_pred_marginal = np.clip(y_true + 0.99 * base_err, 0.15, 1.15)
        rep_marg = audit_model(
            "Marginal-1pct-Model", "Adversarial_T07B", train_cells, cal_cells, test_df,
            y_true, y_pred_marginal, y_pred_marginal - 0.16, y_pred_marginal + 0.16,
            baseline_pred=base_pred, regime_col="chemistry", phys_bounds=PHYSICAL_BOUNDS["soh"],
        )
        self.assertFalse(rep_marg.passed)
        self.assertFalse(rep_marg.checks["beats_physics_baseline"])
        self.assertLess(rep_marg.metrics["relative_mae_improvement"], LayaConfig().min_relative_improvement)

        _record_test_result(
            test_id="test_07_baseline_non_dominance_blocked",
            title="Physics Baseline Non-Dominance (Worse & +1% Marginal)",
            category="Dominance Gate",
            moat_scope="Moat 2 (Laya-v2)",
            attack_vector="Submit models with -10% (worse) and +1% (marginal) MAE vs physics baseline",
            expected_guard="beats_physics_baseline=False (<3.0% threshold) -> FAIL-CLOSED",
            evidence={
                "worse_rel_improvement": rep_worse.metrics["relative_mae_improvement"],
                "worse_passed": rep_worse.passed,
                "marginal_rel_improvement": rep_marg.metrics["relative_mae_improvement"],
                "marginal_passed": rep_marg.passed,
                "min_required_improvement": LayaConfig().min_relative_improvement,
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_08_ood_chemistry_shock_triggers_abstain_and_probe(self) -> None:
        t0 = time.perf_counter()
        cycles_path = ROOT / "data" / "consolidated" / "cycles.parquet"
        cols = [
            "cell_id", "chemistry", "nominal_capacity_ah",
            "v_max_v", "v_mean_discharge_v", "dqdv_peak_v",
            "dqdv_area_high_v", "dqdv_area_mid_v",
        ]
        df = pd.read_parquet(cycles_path, columns=cols)
        q_nom = df["nominal_capacity_ah"].clip(lower=0.1)
        df["dqdv_ah_norm"] = df["dqdv_area_high_v"] / q_nom
        df["dqdv_am_norm"] = df["dqdv_area_mid_v"] / q_nom

        manifold_cols = ["v_max_v", "v_mean_discharge_v", "dqdv_peak_v", "dqdv_ah_norm", "dqdv_am_norm"]
        id_df = df[df["chemistry"].isin(["NMC", "NCA", "LCO", "NMC_LCO"])].copy()
        ood_df = df[df["chemistry"] == "LFP"].copy()

        # Cell-disjoint split inside in-domain chemistries to verify low false abstention too
        id_cells = sorted(id_df["cell_id"].unique().tolist())
        train_cells = set(id_cells[::2] + id_cells[1::4])
        val_id_df = id_df[~id_df["cell_id"].isin(train_cells)]
        train_id_df = id_df[id_df["cell_id"].isin(train_cells)]

        calibrator = SplitConformalCalibrator(alpha=0.10, ood_threshold=4.5)
        calibrator.fit_ood(train_id_df[manifold_cols].to_numpy(dtype=float))
        calibrator.q_hat = 0.05

        X_ood = ood_df[manifold_cols].to_numpy(dtype=float)
        X_val_id = val_id_df[manifold_cols].to_numpy(dtype=float)

        ood_scores = calibrator.ood_score(X_ood)
        id_scores = calibrator.ood_score(X_val_id)

        _, _, ood_abstain = calibrator.predict_interval(np.zeros(len(X_ood)), X=X_ood)
        _, _, id_abstain = calibrator.predict_interval(np.zeros(len(X_val_id)), X=X_val_id)

        ood_abstain_rate = float(np.mean(ood_abstain))
        id_false_abstain_rate = float(np.mean(id_abstain))
        directive = "ABSTAIN_AND_PROBE" if ood_abstain_rate > 0.95 else "SERVE_PREDICTION"

        self.assertGreater(ood_abstain_rate, 0.95)
        self.assertLess(id_false_abstain_rate, 0.05)
        self.assertEqual(directive, "ABSTAIN_AND_PROBE")

        _record_test_result(
            test_id="test_08_ood_chemistry_shock_triggers_abstain_and_probe",
            title="Real Cross-Chemistry OOD Shock (NMC/NCA/LCO -> LFP)",
            category="OOD Epistemic Safety",
            moat_scope="Moat 2 (Laya-v2 -> Moat 3)",
            attack_vector="Train Mahalanobis manifold on real NMC/NCA/LCO/NMC_LCO cycles, feed 64,905 real LFP cycles",
            expected_guard=">95% LFP abstention triggering ABSTAIN_AND_PROBE & <5% in-domain false abstention",
            evidence={
                "n_train_indomain_cycles": int(len(train_id_df)),
                "n_val_indomain_cycles": int(len(val_id_df)),
                "n_ood_lfp_cycles": int(len(ood_df)),
                "mahalanobis_threshold": round(float(calibrator.mahal_threshold_), 4),
                "indomain_mahal_median": round(float(np.median(id_scores)), 4),
                "lfp_ood_mahal_median": round(float(np.median(ood_scores)), 4),
                "lfp_ood_abstention_rate": round(ood_abstain_rate, 5),
                "indomain_false_abstention_rate": round(id_false_abstain_rate, 5),
                "emitted_directive": directive,
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_09_closed_loop_moat2_to_moat3_oed_collapse(self) -> None:
        t0 = time.perf_counter()
        cfg = CellOEDConfig()
        gov = FisherOEDGovernor(cfg)
        theta_nom = np.asarray(cfg.theta_nom, dtype=float)

        # 1. Evaluate passive constant-current telemetry -> Laya-v2 identifiability gate
        u_passive = gov.build_passive_cc_waveform(c_rate=0.5)
        trigger = gov.trigger_probe_if_needed(u_passive, max_allowed_rel_std_pct=10.0)
        self.assertTrue(trigger["triggered"])
        self.assertEqual(trigger["directive"], "ABSTAIN_AND_PROBE")
        self.assertGreater(trigger["passive_worst_rel_crlb_pct"], 10.0)

        fm_passive = gov.model.fisher_metrics(theta_nom, u_passive, steady_init=True)

        # 2. Invoke Moat 3 Fisher-OED active micro-probe synthesis upon ABSTAIN_AND_PROBE
        oed_out = gov.optimize_d_optimal_probe(seed=7)
        fm_oed = oed_out["fisher"]
        sim_oed = oed_out["sim"]

        trace_passive = float(fm_passive["a_opt_trace"])
        trace_oed = float(fm_oed["a_opt_trace"])
        trace_reduction_pct = 100.0 * (trace_passive - trace_oed) / trace_passive
        net_soc_pct = float(sim_oed["net_soc_change_pct"])
        peak_i = float(np.max(np.abs(oed_out["current_a"])))
        v_min = float(np.min(sim_oed["voltage_v"]))
        v_max = float(np.max(sim_oed["voltage_v"]))

        self.assertGreater(trace_reduction_pct, 90.0)
        self.assertAlmostEqual(net_soc_pct, 0.0, places=7)
        self.assertLessEqual(peak_i, cfg.i_max_a + 1e-9)
        self.assertGreaterEqual(v_min, cfg.v_min_v)
        self.assertLessEqual(v_max, cfg.v_max_v)

        _record_test_result(
            test_id="test_09_closed_loop_moat2_to_moat3_oed_collapse",
            title="Closed-Loop Moat 2 -> Moat 3 Fisher-OED CRLB Collapse",
            category="Closed-Loop Integration",
            moat_scope="Moat 2 + Moat 3 (Curve-3)",
            attack_vector="Passive 0.5C telemetry causes Fisher unidentifiability (>10% CRLB on R_ct/tau_d)",
            expected_guard="ABSTAIN_AND_PROBE -> D-optimal micro-probe collapses CRLB trace >90% at 0.0% net SOC",
            evidence={
                "directive": trigger["directive"],
                "passive_worst_rel_crlb_pct": round(trigger["passive_worst_rel_crlb_pct"], 3),
                "passive_crlb_trace": round(trace_passive, 6),
                "oed_crlb_trace": round(trace_oed, 6),
                "crlb_trace_reduction_pct": round(trace_reduction_pct, 3),
                "oed_net_soc_change_pct": round(net_soc_pct, 8),
                "oed_dissipated_energy_mwh": round(float(sim_oed["dissipated_energy_mwh"]), 3),
                "oed_voltage_window_v": [round(v_min, 4), round(v_max, 4)],
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_10_moat1_analytical_jacobian_and_prior_consistency(self) -> None:
        t0 = time.perf_counter()
        params = PriorParameters(
            a_sei_ref=2.2e-3,
            a_sei_raw=2.2e-3 * float(np.exp(38000.0 / (8.314462618 * 298.15))),
            ea_j_mol=38000.0,
            a_cyc=1.4e-4,
            a_knee=1.8e-6,
            n_knee=120.0,
        )
        prior = MechanisticDegradationPrior(params=params)

        # Include both pre-knee (N < 120) and post-knee (N > 120) cycles across 3 temperatures
        cycles = np.array([10.0, 40.0, 90.0, 150.0, 220.0, 300.0])
        temps_c = np.array([5.0, 15.0, 25.0, 25.0, 35.0, 45.0])
        temps_k = temps_c + 273.15

        jac_analytic = prior.jacobian_wrt_params(cycles, temps_c)
        self.assertEqual(jac_analytic.shape, (len(cycles), 5))

        theta0 = np.array(
            [params.a_sei_ref, params.ea_j_mol, params.a_cyc, params.a_knee, params.n_knee],
            dtype=float,
        )
        jac_fd = np.zeros_like(jac_analytic)
        for j in range(5):
            eps = max(abs(theta0[j]) * 1e-6, 1e-9)
            th_p = theta0.copy()
            th_m = theta0.copy()
            th_p[j] += eps
            th_m[j] -= eps
            f_p = MechanisticDegradationPrior.evaluate_soh(cycles, temps_k, *th_p)
            f_m = MechanisticDegradationPrior.evaluate_soh(cycles, temps_k, *th_m)
            jac_fd[:, j] = (f_p - f_m) / (2.0 * eps)

        rel_err = np.abs(jac_analytic - jac_fd) / np.maximum(np.abs(jac_fd), 1e-12)
        max_rel_err = float(np.max(rel_err))
        self.assertLess(max_rel_err, 1e-6)

        # Verify physical monotonicity at constant temperature (SOH strictly decreasing with cycles)
        n_mono = np.arange(1, 251, dtype=float)
        soh_25 = prior.predict_soh(n_mono, 25.0)
        soh_45 = prior.predict_soh(n_mono, 45.0)
        self.assertTrue(np.all(np.diff(soh_25) < 0.0))
        self.assertTrue(np.all(soh_45 < soh_25))  # Higher temp -> faster Arrhenius SEI fade
        self.assertTrue(np.all(np.isfinite(soh_25)) and np.all(soh_25 <= 1.0))

        # Verify component additivity: soh_pred == 1 - total_loss
        comps = prior.predict_components(cycles, temps_c)
        additivity_err = float(np.max(np.abs((1.0 - comps["total_loss"]) - comps["soh_pred"])))
        self.assertLess(additivity_err, 1e-12)

        _record_test_result(
            test_id="test_10_moat1_analytical_jacobian_and_prior_consistency",
            title="Moat 1 Analytical Jacobian & Arrhenius Prior Physics",
            category="Electrochemical Physics Integrity",
            moat_scope="Moat 1 (Mechanistic Core)",
            attack_vector="Verify 5-param closed-form Jacobian (SEI, Ea, Cyclic, Knee, N_k) vs central finite diffs",
            expected_guard="max_rel_error < 1e-6, strict monotonicity, Arrhenius ordering (45C < 25C)",
            evidence={
                "jacobian_max_rel_error": max_rel_err,
                "component_additivity_error": additivity_err,
                "monotonic_decay_verified": True,
                "arrhenius_thermal_ordering_verified": True,
                "soh_at_c250_25c": round(float(soh_25[-1]), 5),
                "soh_at_c250_45c": round(float(soh_45[-1]), 5),
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_11_lakehouse_physical_and_schema_audit(self) -> None:
        t0 = time.perf_counter()
        cycles_path = ROOT / "data" / "consolidated" / "cycles.parquet"
        elf_path = ROOT / "data" / "consolidated" / "early_life_features.parquet"

        cyc = pd.read_parquet(cycles_path)
        elf = pd.read_parquet(elf_path)

        # 1. Schema completeness
        missing_cols = [c for c in CYCLE_REQUIRED_COLUMNS if c not in cyc.columns]
        self.assertEqual(missing_cols, [], f"Missing required columns: {missing_cols}")

        # 2. Core columns strictly zero NaN
        core_zero_nan_cols = [
            "cell_id", "source_dataset", "chemistry", "form_factor",
            "nominal_capacity_ah", "ambient_temp_c", "cycle_index",
            "discharge_capacity_ah", "soh", "v_min_v", "v_max_v",
            "v_mean_discharge_v", "temp_mean_c", "temp_max_c",
            "dqdv_peak_v", "dqdv_peak_height", "dqdv_area_high_v",
            "dqdv_area_mid_v", "discharge_energy_wh", "is_censored",
        ]
        nan_counts = {c: int(cyc[c].isna().sum()) for c in core_zero_nan_cols}
        self.assertEqual(sum(nan_counts.values()), 0, f"Core NaNs found: {nan_counts}")

        # 3. 100% PHYSICAL_BOUNDS compliance
        bound_violations: Dict[str, int] = {}
        for col, (lo, hi) in PHYSICAL_BOUNDS.items():
            s = cyc[col].dropna()
            viol = int(((s < lo) | (s > hi)).sum())
            bound_violations[col] = viol
            self.assertEqual(viol, 0, f"PHYSICAL_BOUNDS violation in {col}: {viol}")

        # 4. Monotonic 1-based cycle_index per cell & non-negative RUL
        for cid, g in cyc.groupby("cell_id", sort=False):
            ci = g["cycle_index"].to_numpy()
            self.assertGreaterEqual(int(ci[0]), 1, f"Non-1-based cycle_index in {cid}")
            self.assertTrue(bool(np.all(np.diff(ci) > 0)), f"Non-monotonic cycle_index in {cid}")
        rul_valid = cyc["rul_cycles"].dropna()
        self.assertTrue(bool((rul_valid >= 0).all()))

        # 5. Early-life features zero-leakage horizon check: max_cycle_used_50 < min(cycle_life_eol80)
        max_cyc_used_50 = int(elf["max_cycle_used_50"].dropna().max())
        min_eol80 = float(elf["cycle_life_eol80"].dropna().min())
        self.assertLess(max_cyc_used_50, min_eol80)

        _record_test_result(
            test_id="test_11_lakehouse_physical_and_schema_audit",
            title="Multi-Chemistry Lakehouse Schema & Physical Bounds Audit",
            category="Data Integrity & Zero-Leakage",
            moat_scope="Lakehouse (6 Labs / 5 Chemistries)",
            attack_vector="Audit 131,356 cycles & 133 cells for missing schema, NaNs, bound breaches & early-life lookahead",
            expected_guard="0 schema gaps, 0 core NaNs, 0 PHYSICAL_BOUNDS breaches, max_cycle_used_50 < min(EOL80)",
            evidence={
                "total_cells": int(cyc["cell_id"].nunique()),
                "total_valid_cycles": int(len(cyc)),
                "core_nan_total": int(sum(nan_counts.values())),
                "physical_bounds_violations_total": int(sum(bound_violations.values())),
                "max_cycle_used_50": max_cyc_used_50,
                "min_observed_eol80": min_eol80,
                "zero_leakage_margin_cycles": round(min_eol80 - max_cyc_used_50, 1),
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def test_12_cross_artifact_consistency_audit(self) -> None:
        t0 = time.perf_counter()
        paths = {
            "consolidation_report": ROOT / "data" / "consolidated" / "consolidation_report.json",
            "moat1_electrochem": ROOT / "artifacts" / "experiments" / "moat1_electrochem.json",
            "moat2_ml_benchmarks": ROOT / "artifacts" / "experiments" / "moat2_ml_benchmarks.json",
            "moat3_governor": ROOT / "artifacts" / "experiments" / "moat3_governor.json",
        }
        docs: Dict[str, Any] = {}
        _ARTIFACT_SHA256.clear()
        for key, p in paths.items():
            self.assertTrue(p.exists(), f"Missing artifact: {p}")
            _ARTIFACT_SHA256[key] = _sha256_file(p)
            docs[key] = json.loads(p.read_text(encoding="utf-8"))

        cr = docs["consolidation_report"]
        m1 = docs["moat1_electrochem"]
        m2 = docs["moat2_ml_benchmarks"]
        m3 = docs["moat3_governor"]

        checks: List[Dict[str, Any]] = []

        def verify(name: str, ok: bool, detail: str) -> None:
            checks.append({"check": name, "passed": bool(ok), "detail": detail})
            self.assertTrue(ok, f"Consistency check failed [{name}]: {detail}")

        # 1. Lakehouse <-> Moat 2 global totals & disjoint split accounting
        verify(
            "lakehouse_vs_moat2_cell_count",
            cr["summary"]["total_cells"] == m2["metadata"]["total_cells"] == 133,
            f"lakehouse={cr['summary']['total_cells']}, moat2={m2['metadata']['total_cells']}",
        )
        verify(
            "lakehouse_vs_moat2_cycle_count",
            cr["summary"]["total_valid_cycles"] == m2["metadata"]["total_cycles"] == 131356,
            f"lakehouse={cr['summary']['total_valid_cycles']}, moat2={m2['metadata']['total_cycles']}",
        )
        si = m2["metadata"]["split_integrity"]
        verify(
            "moat2_split_disjoint_and_sum",
            si["zero_leakage_cell_disjoint"]
            and (si["n_train_cells"] + si["n_cal_cells"] + si["n_test_cells"] == 133)
            and all(v == 0 for v in si["overlaps"].values()),
            f"79+27+27={si['n_train_cells']+si['n_cal_cells']+si['n_test_cells']}, overlaps={si['overlaps']}",
        )
        a1 = m2["task_a1_diagnostic_soh"]
        verify(
            "moat2_a1_cycle_partition_exact",
            a1["n_train_cycles"] + a1["n_cal_cycles"] + a1["n_test_cycles"] == 131356,
            f"{a1['n_train_cycles']}+{a1['n_cal_cycles']}+{a1['n_test_cycles']}={a1['n_train_cycles']+a1['n_cal_cycles']+a1['n_test_cycles']}",
        )
        verify(
            "lakehouse_vs_task_b_labeled_eol",
            cr["summary"]["total_labeled_eol_cells"] == m2["task_b_early_life_all97"]["n_cells"] == 97,
            f"lakehouse={cr['summary']['total_labeled_eol_cells']}, task_b={m2['task_b_early_life_all97']['n_cells']}",
        )
        verify(
            "lakehouse_vs_task_c_lfp_ood",
            cr["by_chemistry"]["LFP"]["n_cells"] == m2["task_c_cross_chemistry_ood_lfp"]["n_ood_lfp_cells"] == 18
            and cr["by_chemistry"]["LFP"]["n_valid_cycles"] == m2["task_c_cross_chemistry_ood_lfp"]["n_ood_lfp_cycles"] == 64905,
            f"LFP cells=18, cycles=64905",
        )

        # 2. Moat 1 PyBaMM DFN mechanistic conservation & plating onset consistency
        verify(
            "moat1_4_regimes_all_dfn",
            m1["n_regimes"] == 4
            and all(r["solver_provenance"]["model_used"] == "DFN" for r in m1["regimes"].values()),
            "All 4 operating regimes solved natively via full PyBaMM OKane2022 DFN (0 SPMe fallbacks)",
        )
        verify(
            "moat1_jacobian_precision",
            m1["joint_arrhenius_prior_validation"]["jacobian_fd_max_rel_error"] < 1e-6,
            f"max_rel_err={m1['joint_arrhenius_prior_validation']['jacobian_fd_max_rel_error']:.2e}",
        )
        for rname, r in m1["regimes"].items():
            md = r["mechanistic_decomposition"]
            rp = r["resistance_and_plating_onset"]
            verify(
                f"moat1_{rname}_lli_share_conservation",
                abs((md["sei_share_of_lli_pct"] + md["plating_share_of_lli_pct"]) - 100.0) < 0.05,
                f"SEI={md['sei_share_of_lli_pct']}% + Plating={md['plating_share_of_lli_pct']}%",
            )
            verify(
                f"moat1_{rname}_plating_onset_potential_consistency",
                rp["plating_onset_detected"] == (rp["min_anode_surface_potential_v"] < 0.0),
                f"min_phi={rp['min_anode_surface_potential_v']}V -> onset={rp['plating_onset_detected']}",
            )

        # 3. Moat 2 internal mathematical verification (MAE improvements & Laya gate verdicts)
        for task_key in ["task_a1_diagnostic_soh", "task_a2_horizon50_forecast"]:
            models = m2[task_key]["models"]
            base_mae = models["Physics-Arrhenius-SEI"]["metrics"]["cell_weighted_mae"]
            for mname, mdata in models.items():
                expected_pass = all(mdata["checks_chem"].values()) and all(mdata["checks_stage"].values())
                verify(
                    f"moat2_{task_key}_{mname}_laya_verdict",
                    mdata["passed_all_laya_gates"] == expected_pass,
                    f"passed={mdata['passed_all_laya_gates']}",
                )
                if "relative_mae_improvement" in mdata["metrics"]:
                    recalc = (base_mae - mdata["metrics"]["cell_weighted_mae"]) / base_mae
                    reported = mdata["metrics"]["relative_mae_improvement"]
                    verify(
                        f"moat2_{task_key}_{mname}_rel_mae_math",
                        abs(recalc - reported) < 5e-4,
                        f"recalc={recalc:.4f} vs reported={reported:.4f}",
                    )

        # 4. Moat 3 Engine A (Fisher-OED) & Engine B (PyBaMM Counterfactual) math verification
        ea = m3["engine_a_fisher_oed"]
        p_pas = ea["protocols"]["passive_cc"]
        p_oed = ea["protocols"]["dctg_fisher_oed"]
        trace_red = 100.0 * (p_pas["fisher"]["a_opt_trace"] - p_oed["fisher"]["a_opt_trace"]) / p_pas["fisher"]["a_opt_trace"]
        verify(
            "moat3_engine_a_crlb_trace_math",
            abs(trace_red - ea["summary_gains"]["vs_passive_cc"]["crlb_trace_reduction_pct"]) < 1e-6,
            f"trace_reduction={trace_red:.4f}%",
        )
        verify(
            "moat3_engine_a_zero_net_soc",
            abs(p_oed["net_soc_change_pct"]) < 1e-9,
            f"net_soc_change_pct={p_oed['net_soc_change_pct']}",
        )

        eb = m3["engine_b_counterfactual_charging"]
        hm = eb["headline_matched_comparison"]
        pb = eb["protocols"]["baseline_2p5c_cccv"]
        po = eb["protocols"]["dctg_matched_optimal"]
        plat_red = 100.0 * (pb["plating_lli_total_mah"] - po["plating_lli_total_mah"]) / pb["plating_lli_total_mah"]
        tot_red = 100.0 * (pb["total_lli_mah"] - po["total_lli_mah"]) / pb["total_lli_mah"]
        verify(
            "moat3_engine_b_plating_reduction_math",
            abs(plat_red - hm["plating_lli_reduction_pct"]) < 1e-6,
            f"plating_reduction={plat_red:.4f}% ({pb['plating_lli_total_mah']:.3f} -> {po['plating_lli_total_mah']:.3f} mAh)",
        )
        verify(
            "moat3_engine_b_total_lli_reduction_math",
            abs(tot_red - hm["total_lli_mah_reduction_pct"]) < 1e-6,
            f"total_lli_reduction={tot_red:.4f}%",
        )
        verify(
            "moat3_engine_b_zero_cheat_gates",
            bool(hm["time_match_gate_passed"]) and bool(hm["capacity_match_gate_passed"]),
            f"time_diff={hm['charge_time_diff_pct']:.3f}%, cap_diff={hm['delivered_capacity_diff_pct']:.3f}%",
        )

        _CONSISTENCY_CHECKS.clear()
        _CONSISTENCY_CHECKS.extend(checks)

        _record_test_result(
            test_id="test_12_cross_artifact_consistency_audit",
            title="Cross-Artifact Provenance & Mathematical Consistency Audit",
            category="Audit & Anti-Fabrication",
            moat_scope="All Moats (Lakehouse + M1 + M2 + M3)",
            attack_vector="Recompute & cross-verify every headline KPI, ratio, and conservation law across all 4 JSON artifacts",
            expected_guard="100% mathematical consistency + immutable SHA-256 audit ledger written",
            evidence={
                "total_consistency_checks": len(checks),
                "passed_consistency_checks": sum(1 for c in checks if c["passed"]),
                "artifacts_fingerprinted": list(_ARTIFACT_SHA256.keys()),
                "ledger_output_path": str(LEDGER_PATH),
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

        _write_ledger()
        self.assertTrue(LEDGER_PATH.exists())


def tearDownModule() -> None:
    if _LEDGER_TESTS:
        _write_ledger()


if __name__ == "__main__":
    unittest.main(verbosity=2)
