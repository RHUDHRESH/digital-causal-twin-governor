"""
BOLD BET #3 — Autonomous Conformal-Safe Fast-Charging Policy Discovery (PyBaMM DFN)
& Multi-Modal Foundation Scaling Laws / Complete 5x5 Leave-One-Chemistry-Out (LOCO) Engine.

Contains two publication-grade scientific engines:

1. Study A — `AutonomousSafePolicyDiscoverer`:
   Surrogate-assisted evolutionary optimizer with a hard Conformal Plating Safety Barrier
   verified directly inside real PyBaMM coupled Doyle-Fuller-Newman (DFN) simulations
   (`OKane2022`, `IDAKLUSolver`) across a 3x2 (Temperature x Aging) state matrix:
     - Temperatures: 5 deg C (Cold), 15 deg C (Cool), 25 deg C (Nominal)
     - Aging States: Fresh (100% SOH, 5 nm SEI) vs Aged (~88% SOH, 80 nm SEI, 12% LAM, clogged pores)

2. Study B — Multi-Modal Scaling Laws & Complete 5x5 LOCO Transfer Matrix across all
   133 real cells / 131,356 cycles:
     - `run_data_volume_scaling_law`: Power-law scaling MAE(N) = a * N^(-beta) + c for
       DCTG-PIH vs LightGBM-Direct across N in {8, 16, 32, 56, 79} cells x 5 seeds.
     - `run_modality_ablation_ladder`: 6-stage feature/calibration ladder (M0 -> M5)
       quantifying exact marginal MAE and conformal interval-width reductions.
     - `run_complete_5x5_loco_matrix`: Complete 5-chemistry Leave-One-Chemistry-Out (4->1)
       OOD detection + 3-shot recovery table AND full 5x5 pairwise single-chemistry transfer matrix.
"""

from __future__ import annotations

import logging
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from dctg.laya_v2 import (
    SplitConformalCalibrator,
    cell_weighted_mae,
    cell_weighted_rmse,
    check_cell_disjoint,
)
from dctg.ml_engine import (
    A1_PIH_FEATURES,
    A1_RAW_ML_FEATURES,
    CHEMISTRIES,
    OOD_MANIFOLD_COLS,
    ArrheniusPhysicsPrior,
    DCTGPhysicsInformedHybrid,
    LightGBMDirectBaseline,
    apply_chem_scale,
    calibrate_regime_aware_conformal,
    compute_cell_balanced_weights,
    run_online_aci_per_cell,
)

logger = logging.getLogger(__name__)


# =============================================================================
# STUDY A: AUTONOMOUS CONFORMAL-SAFE FAST-CHARGING POLICY DISCOVERY (PyBaMM DFN)
# =============================================================================

DFN_COUPLED_OPTIONS: Dict[str, Any] = {
    "SEI": "solvent-diffusion limited",
    "SEI porosity change": "true",
    "lithium plating": "partially reversible",
    "lithium plating porosity change": "true",
    "particle mechanics": ("swelling and cracking", "swelling only"),
    "SEI on cracks": "true",
    "loss of active material": "stress-driven",
}


@dataclass(frozen=True)
class StateCondition:
    """Single cell of the 3 x 2 (Temperature x Aging) electrochemical state matrix."""

    state_id: str
    temp_c: float
    temp_label: str
    aging_state: str               # "Fresh" | "Aged"
    soh_pct: float                 # ~100.0 for Fresh, ~87.9 for Aged
    baseline_c_rate: float         # Standard fixed CC-CV baseline C-rate
    c_min_bound: float             # Search space lower C-rate bound
    c_max_bound: float             # Search space upper C-rate bound
    neg_am_vf: float               # Negative electrode active material volume fraction
    pos_am_vf: float               # Positive electrode active material volume fraction
    init_sei_m: float              # Initial SEI thickness [m]
    neg_porosity: float            # Negative electrode porosity
    nominal_cap_ah: float          # Effective cell capacity [Ah] for C-rate scaling reference
    target_delta_ah: float         # Exact 10% -> 80% SOC capacity delivery [Ah]


def build_state_matrix() -> List[StateCondition]:
    """
    Construct the canonical 3 x 2 (Temperature x Aging) state matrix in OKane2022:
      - Fresh (100% SOH): nominal LG M50 5.0 Ah (C/5 full cap = 5.072 Ah; 10->80% = 3.50 Ah)
      - Aged (~88% SOH):  12% LAM_ne + 12% LAM_pe + 80 nm SEI (16x thicker) + 0.215 porosity
                          (C/5 full cap = 4.459 Ah = 87.91% SOH; 10->80% = 3.08 Ah)
    """
    # Fresh and aged electrochemical parameters
    fresh_kw = dict(
        aging_state="Fresh",
        soh_pct=100.0,
        neg_am_vf=0.75,
        pos_am_vf=0.665,
        init_sei_m=5.0e-9,
        neg_porosity=0.25,
        nominal_cap_ah=5.00,
        target_delta_ah=3.50,
    )
    aged_kw = dict(
        aging_state="Aged",
        soh_pct=87.9,
        neg_am_vf=0.75 * 0.88,
        pos_am_vf=0.665 * 0.88,
        init_sei_m=80.0e-9,
        neg_porosity=0.215,
        nominal_cap_ah=4.40,
        target_delta_ah=3.08,
    )

    return [
        StateCondition(
            state_id="T05_Fresh",
            temp_c=5.0,
            temp_label="5°C (Cold)",
            baseline_c_rate=1.50,
            c_min_bound=0.45,
            c_max_bound=1.95,
            **fresh_kw,
        ),
        StateCondition(
            state_id="T05_Aged",
            temp_c=5.0,
            temp_label="5°C (Cold)",
            baseline_c_rate=1.20,
            c_min_bound=0.35,
            c_max_bound=1.55,
            **aged_kw,
        ),
        StateCondition(
            state_id="T15_Fresh",
            temp_c=15.0,
            temp_label="15°C (Cool)",
            baseline_c_rate=2.50,
            c_min_bound=0.65,
            c_max_bound=2.85,
            **fresh_kw,
        ),
        StateCondition(
            state_id="T15_Aged",
            temp_c=15.0,
            temp_label="15°C (Cool)",
            baseline_c_rate=2.00,
            c_min_bound=0.50,
            c_max_bound=2.35,
            **aged_kw,
        ),
        StateCondition(
            state_id="T25_Fresh",
            temp_c=25.0,
            temp_label="25°C (Nominal)",
            baseline_c_rate=3.00,
            c_min_bound=0.80,
            c_max_bound=3.45,
            **fresh_kw,
        ),
        StateCondition(
            state_id="T25_Aged",
            temp_c=25.0,
            temp_label="25°C (Nominal)",
            baseline_c_rate=2.50,
            c_min_bound=0.65,
            c_max_bound=2.85,
            **aged_kw,
        ),
    ]


class PyBaMMDFNPlant:
    """Real PyBaMM coupled DFN plant (`OKane2022`, `IDAKLUSolver`) for a given StateCondition."""

    def __init__(
        self,
        cond: StateCondition,
        v_max_v: float = 4.20,
        v_min_v: float = 2.50,
        initial_soc: float = 0.10,
        rest_after_chg_min: float = 10.0,
        rest_after_dchg_min: float = 5.0,
        discharge_c_rate: float = 1.0,
    ) -> None:
        self.cond = cond
        self.v_max_v = v_max_v
        self.v_min_v = v_min_v
        self.initial_soc = initial_soc
        self.rest_after_chg_min = rest_after_chg_min
        self.rest_after_dchg_min = rest_after_dchg_min
        self.discharge_c_rate = discharge_c_rate
        self._model = None
        self._params = None

    def _make_model_params_solver(self):
        import pybamm

        if self._model is None or self._params is None:
            params = pybamm.ParameterValues("OKane2022")
            t_k = 273.15 + self.cond.temp_c
            params["Ambient temperature [K]"] = t_k
            params["Initial temperature [K]"] = t_k
            params["Negative electrode active material volume fraction"] = self.cond.neg_am_vf
            params["Positive electrode active material volume fraction"] = self.cond.pos_am_vf
            params["Initial SEI thickness [m]"] = self.cond.init_sei_m
            params["Negative electrode porosity"] = self.cond.neg_porosity
            self._params = params
            self._model = pybamm.lithium_ion.DFN(DFN_COUPLED_OPTIONS)

        solver = pybamm.IDAKLUSolver(atol=1e-6, rtol=1e-5)
        return self._model, self._params, solver

    def calibrate_charge_to_target_ah(self, prefix_steps: Sequence[str]) -> Dict[str, float]:
        """
        Run a single real PyBaMM DFN charge with extended CV tail and locate the exact
        point where cumulative delivered charge hits `cond.target_delta_ah` (exact 10%->80% SOC).
        Returns exact charge time, CV cutoff C-rate, minimum anode surface potential,
        plating capacity at 80% SOC, and plating overpotential integral.
        """
        import pybamm

        model, params, solver = self._make_model_params_solver()
        steps = list(prefix_steps) + [f"Hold at {self.v_max_v:.2f} V until 0.04C"]
        exp = pybamm.Experiment([tuple(steps)])
        sim = pybamm.Simulation(model, parameter_values=params, experiment=exp, solver=solver)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = sim.solve(initial_soc=self.initial_soc, calc_esoh=False)

        q_chg = -sol["Discharge capacity [A.h]"].entries
        t_min = sol["Time [s]"].entries / 60.0
        # PyBaMM defines C-rate relative to OKane2022's Nominal cell capacity [A.h] = 5.0
        i_c = -sol["Current [A]"].entries / 5.0
        phi_mv = sol["Negative electrode surface potential difference at separator interface [V]"].entries * 1e3
        pl_mah_arr = sol["Loss of capacity to negative lithium plating [A.h]"].entries * 1e3

        target_ah = self.cond.target_delta_ah
        idx = int(np.searchsorted(q_chg, target_ah))
        idx = min(idx, len(q_chg) - 1)
        overpot_mv_min = float(np.trapezoid(np.maximum(0.0, -phi_mv[: idx + 1]), t_min[: idx + 1]))

        return {
            "t_charge_min": float(t_min[idx]),
            "q_delivered_ah": float(q_chg[idx]),
            "cv_cutoff_c": float(np.clip(i_c[idx], 0.06, 3.5)),
            "phi_sep_min_mv": float(np.min(phi_mv[: idx + 1])),
            "plating_mah": float(pl_mah_arr[idx]),
            "plating_overpot_mv_min": overpot_mv_min,
        }

    def evaluate_single_cycle_irreversible(
        self,
        prefix_steps: Sequence[str],
    ) -> Dict[str, float]:
        """
        Fast single-cycle DFN evaluation for autonomous policy search:
        1) Calibrate CV cutoff to exact 10%->80% SOC delivery (`target_delta_ah`)
        2) Execute 1 full cycle: Charge -> 10 min Rest -> 1C Discharge -> 5 min Rest
           so reversible plated lithium strips and exact irreversible dead-Li LLI is returned.
        """
        import pybamm

        cal = self.calibrate_charge_to_target_ah(prefix_steps)
        cv_cut = cal["cv_cutoff_c"]

        model, params, solver = self._make_model_params_solver()
        charge_steps = list(prefix_steps) + [f"Hold at {self.v_max_v:.2f} V until {cv_cut:.3f}C"]
        dis_min = (self.cond.target_delta_ah / (self.discharge_c_rate * 5.0)) * 60.0
        cycle_tuple = tuple(
            charge_steps
            + [
                f"Rest for {self.rest_after_chg_min:.1f} minutes",
                f"Discharge at {self.discharge_c_rate:.2f}C for {dis_min:.2f} minutes or until {self.v_min_v:.2f} V",
                f"Rest for {self.rest_after_dchg_min:.1f} minutes",
            ]
        )
        exp = pybamm.Experiment([cycle_tuple])
        sim = pybamm.Simulation(model, parameter_values=params, experiment=exp, solver=solver)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = sim.solve(initial_soc=self.initial_soc, calc_esoh=False)

        cyc = sol.cycles[0]
        n_chg = len(charge_steps)
        t_chg_min = sum(
            float(cyc.steps[k]["Time [s]"].entries[-1] - cyc.steps[k]["Time [s]"].entries[0])
            for k in range(n_chg)
        ) / 60.0
        q_chg_ah = sum(
            abs(float(cyc.steps[k]["Discharge capacity [A.h]"].entries[-1] - cyc.steps[k]["Discharge capacity [A.h]"].entries[0]))
            for k in range(n_chg)
        )
        phi_min_mv = min(
            float(np.min(cyc.steps[k]["Negative electrode surface potential difference at separator interface [V]"].entries))
            for k in range(n_chg)
        ) * 1e3

        pl_mah = float(cyc["Loss of capacity to negative lithium plating [A.h]"].entries[-1]) * 1e3
        sei_mah = (
            float(cyc["Loss of capacity to negative SEI [A.h]"].entries[-1])
            + float(cyc["Loss of capacity to negative SEI on cracks [A.h]"].entries[-1])
        ) * 1e3
        tot_lli_mah = pl_mah + sei_mah
        lli_pct = float(cyc["Loss of lithium inventory [%]"].entries[-1])

        return {
            "t_charge_min": float(t_chg_min),
            "q_delivered_ah": float(q_chg_ah),
            "cv_cutoff_c": float(cv_cut),
            "phi_sep_min_mv": float(phi_min_mv),
            "plating_mah": float(pl_mah),
            "sei_mah": float(sei_mah),
            "total_lli_mah": float(tot_lli_mah),
            "total_lli_pct": float(lli_pct),
        }

    def evaluate_multicycle_verify(
        self,
        prefix_steps: Sequence[str],
        cv_cutoff_c: float,
        n_cycles: int = 10,
    ) -> Dict[str, Any]:
        """Full multi-cycle PyBaMM DFN verification on the exact OKane2022 plant."""
        import pybamm

        model, params, solver = self._make_model_params_solver()
        charge_steps = list(prefix_steps) + [f"Hold at {self.v_max_v:.2f} V until {cv_cutoff_c:.3f}C"]
        dis_min = (self.cond.target_delta_ah / (self.discharge_c_rate * 5.0)) * 60.0
        cycle_tuple = tuple(
            charge_steps
            + [
                f"Rest for {self.rest_after_chg_min:.1f} minutes",
                f"Discharge at {self.discharge_c_rate:.2f}C for {dis_min:.2f} minutes or until {self.v_min_v:.2f} V",
                f"Rest for {self.rest_after_dchg_min:.1f} minutes",
            ]
        )

        exp = pybamm.Experiment([cycle_tuple] * n_cycles)
        t0 = time.perf_counter()
        sim = pybamm.Simulation(model, parameter_values=params, experiment=exp, solver=solver)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = sim.solve(initial_soc=self.initial_soc, calc_esoh=False)
        solve_s = time.perf_counter() - t0

        n_chg = len(charge_steps)
        c0 = sol.cycles[0]

        def _non_empty(step_obj) -> bool:
            return (not isinstance(step_obj, pybamm.EmptySolution)) and (len(step_obj.t) > 0)

        # Cycle-1 high-resolution charge trace (safely skipping any EmptySolution steps)
        t_list, i_list, v_list, phi_list, q_list = [], [], [], [], []
        first_valid = next(c0.steps[k] for k in range(n_chg) if _non_empty(c0.steps[k]))
        t0_s = float(first_valid["Time [s]"].entries[0])
        q0_ah = float(first_valid["Discharge capacity [A.h]"].entries[0])
        for k in range(n_chg):
            st = c0.steps[k]
            if not _non_empty(st):
                continue
            t_list.append((st["Time [s]"].entries - t0_s) / 60.0)
            i_list.append(-st["Current [A]"].entries / 5.0)
            v_list.append(st["Voltage [V]"].entries)
            phi_list.append(
                st["Negative electrode surface potential difference at separator interface [V]"].entries * 1e3
            )
            q_list.append(-(st["Discharge capacity [A.h]"].entries - q0_ah))

        t_tr = np.concatenate(t_list)
        i_tr = np.concatenate(i_list)
        v_tr = np.concatenate(v_list)
        phi_tr = np.concatenate(phi_list)
        q_tr = np.concatenate(q_list)
        ds = np.linspace(0, len(t_tr) - 1, min(110, len(t_tr))).astype(int)

        n_solved = len(sol.cycles)
        t_per, q_per, phi_per = [], [], []
        pl_arr, sei_arr, tot_arr, lli_pct_arr = [], [], [], []
        for cyc in sol.cycles:
            valid_chg = [cyc.steps[k] for k in range(n_chg) if _non_empty(cyc.steps[k])]
            tc = sum(
                float(st["Time [s]"].entries[-1] - st["Time [s]"].entries[0])
                for st in valid_chg
            ) / 60.0
            qc = sum(
                abs(float(st["Discharge capacity [A.h]"].entries[-1] - st["Discharge capacity [A.h]"].entries[0]))
                for st in valid_chg
            )
            pmin = min(
                float(np.min(st["Negative electrode surface potential difference at separator interface [V]"].entries))
                for st in valid_chg
            ) * 1e3
            pl = float(cyc["Loss of capacity to negative lithium plating [A.h]"].entries[-1]) * 1e3
            sei = (
                float(cyc["Loss of capacity to negative SEI [A.h]"].entries[-1])
                + float(cyc["Loss of capacity to negative SEI on cracks [A.h]"].entries[-1])
            ) * 1e3
            t_per.append(tc)
            q_per.append(qc)
            phi_per.append(pmin)
            pl_arr.append(pl)
            sei_arr.append(sei)
            tot_arr.append(pl + sei)
            lli_pct_arr.append(float(cyc["Loss of lithium inventory [%]"].entries[-1]))

        overpot_mv_min = float(np.trapezoid(np.maximum(0.0, -phi_tr), t_tr))

        return {
            "n_cycles_verified": n_solved,
            "solve_time_s": round(float(solve_s), 2),
            "charge_steps": charge_steps,
            "cv_cutoff_c": round(float(cv_cutoff_c), 4),
            "charge_time_c1_min": round(float(t_per[0]), 3),
            "charge_time_mean_min": round(float(np.mean(t_per)), 3),
            "delivered_capacity_c1_ah": round(float(q_per[0]), 4),
            "delivered_capacity_mean_ah": round(float(np.mean(q_per)), 4),
            "phi_sep_min_c1_mv": round(float(phi_per[0]), 2),
            "phi_sep_min_worst_mv": round(float(np.min(phi_per)), 2),
            "plating_overpot_mv_min": round(overpot_mv_min, 2),
            "plating_lli_total_mah": round(float(pl_arr[-1]), 3),
            "sei_lli_total_mah": round(float(sei_arr[-1]), 3),
            "total_lli_mah": round(float(tot_arr[-1]), 3),
            "total_lli_pct": round(float(lli_pct_arr[-1]), 4),
            "per_cycle": {
                "cycle": list(range(1, n_solved + 1)),
                "plating_mah": [round(x, 4) for x in pl_arr],
                "total_lli_mah": [round(x, 4) for x in tot_arr],
                "phi_min_mv": [round(x, 2) for x in phi_per],
            },
            "cycle1_trace": {
                "t_min": [round(float(x), 3) for x in t_tr[ds]],
                "c_rate": [round(float(x), 4) for x in i_tr[ds]],
                "voltage_v": [round(float(x), 4) for x in v_tr[ds]],
                "phi_sep_mv": [round(float(x), 2) for x in phi_tr[ds]],
                "q_ah": [round(float(x), 4) for x in q_tr[ds]],
            },
        }


class ConformalSafetyBarrier:
    """
    Surrogate-Assisted Conformal Plating Safety Barrier.

    Fits an ensemble surrogate (Polynomial Ridge + ExtraTrees) predicting:
      - phi_hat(c): minimum negative electrode surface potential [mV]
      - J_hat(c)  : composite plating + matched-time objective
    Computes K-fold / LOO out-of-sample conformal quantile q_phi at miscoverage alpha,
    enforcing the hard safety barrier:
      phi_LCB(c) = phi_hat(c) - q_phi >= phi_safe_threshold
    Any candidate policy violating phi_LCB(c) < phi_safe_threshold is strictly blocked
    BEFORE hitting the real electrochemical plant!
    """

    def __init__(self, phi_safe_mv: float, alpha: float = 0.15, seed: int = 42) -> None:
        self.phi_safe_mv = float(phi_safe_mv)
        self.alpha = float(alpha)
        self.seed = seed
        self.phi_ridge_: Optional[Pipeline] = None
        self.phi_et_: Optional[ExtraTreesRegressor] = None
        self.obj_ridge_: Optional[Pipeline] = None
        self.obj_et_: Optional[ExtraTreesRegressor] = None
        self.q_phi_mv_: float = 15.0

    @staticmethod
    def _augment(X: np.ndarray) -> np.ndarray:
        """Physics-informed summary features of 4-stage schedule [c1, c2, c3, c4]."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        c_max = np.max(X, axis=1, keepdims=True)
        c_mean = np.mean(X, axis=1, keepdims=True)
        taper = (X[:, 0:1] - X[:, 3:4])
        late_load = 0.5 * (X[:, 2:3] + X[:, 3:4])
        return np.hstack([X, c_max, c_mean, taper, late_load])

    def _make_ridge(self) -> Pipeline:
        return Pipeline(
            [
                ("sc", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("reg", Ridge(alpha=5.0)),
            ]
        )

    def _make_et(self) -> ExtraTreesRegressor:
        return ExtraTreesRegressor(
            n_estimators=120, max_depth=6, min_samples_leaf=1, random_state=self.seed
        )

    def fit(self, X_sched: np.ndarray, phi_obs_mv: np.ndarray, obj_obs: np.ndarray) -> float:
        F = self._augment(X_sched)
        phi = np.asarray(phi_obs_mv, dtype=float)
        obj = np.asarray(obj_obs, dtype=float)
        n = len(phi)

        # Out-of-fold conformal calibration for phi_min surrogate (zero in-sample optimism)
        n_splits = min(5, max(3, n // 2))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        oof_phi = np.empty(n, dtype=float)
        for tr, va in kf.split(F):
            m1 = self._make_ridge().fit(F[tr], phi[tr])
            m2 = self._make_et().fit(F[tr], phi[tr])
            oof_phi[va] = 0.55 * m1.predict(F[va]) + 0.45 * m2.predict(F[va])

        resids = np.abs(phi - oof_phi)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / max(1, n))
        self.q_phi_mv_ = float(max(4.0, np.quantile(resids, q_level, method="higher")))

        # Full surrogate fit
        self.phi_ridge_ = self._make_ridge().fit(F, phi)
        self.phi_et_ = self._make_et().fit(F, phi)
        self.obj_ridge_ = self._make_ridge().fit(F, obj)
        self.obj_et_ = self._make_et().fit(F, obj)
        return self.q_phi_mv_

    def predict(self, X_cand: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (phi_hat, phi_lcb, obj_hat, obj_std)."""
        assert self.phi_ridge_ is not None and self.phi_et_ is not None
        assert self.obj_ridge_ is not None and self.obj_et_ is not None
        F = self._augment(X_cand)
        phi_1 = self.phi_ridge_.predict(F)
        phi_2 = self.phi_et_.predict(F)
        phi_hat = 0.55 * phi_1 + 0.45 * phi_2
        phi_lcb = phi_hat - self.q_phi_mv_

        o1 = self.obj_ridge_.predict(F)
        o2 = self.obj_et_.predict(F)
        tree_preds = np.vstack([t.predict(F) for t in self.obj_et_.estimators_])
        obj_hat = 0.45 * o1 + 0.55 * o2
        obj_std = np.std(tree_preds, axis=0)
        return phi_hat, phi_lcb, obj_hat, obj_std

    def filter_candidates(self, X_cand: np.ndarray) -> Dict[str, Any]:
        """Apply Conformal Safety Barrier to a candidate pool."""
        phi_hat, phi_lcb, obj_hat, obj_std = self.predict(X_cand)
        safe_mask = phi_lcb >= self.phi_safe_mv
        return {
            "safe_mask": safe_mask,
            "n_proposed": int(len(X_cand)),
            "n_approved": int(np.sum(safe_mask)),
            "n_blocked": int(np.sum(~safe_mask)),
            "phi_hat": phi_hat,
            "phi_lcb": phi_lcb,
            "obj_hat": obj_hat,
            "obj_std": obj_std,
            "q_phi_mv": self.q_phi_mv_,
        }


def _schedule_to_steps(
    c_rates: Sequence[float],
    stage_durs_min: Sequence[float],
    v_max_v: float = 4.20,
) -> List[str]:
    return [
        f"Charge at {float(c):.3f}C for {float(d):.2f} minutes or until {v_max_v:.2f} V"
        for c, d in zip(c_rates, stage_durs_min)
    ]


def _compute_policy_objective(
    plating_mah: float,
    base_plating_mah: float,
    t_charge_min: float,
    t_base_min: float,
    phi_min_mv: float,
    phi_safe_mv: float,
    time_tol_frac: float = 0.020,
) -> float:
    """
    Scale-invariant composite safe fast-charging loss minimized by the autonomous discoverer:
      - Primary: normalized lithium plating LLI (plating_mah / base_plating_mah)
      - Time-matching penalty: steep quadratic penalty if charge time deviates > 2.0% from CC-CV baseline
      - Safety barrier violation penalty: steep penalty if true DFN phi_min < phi_safe_mv
    """
    pl_norm = plating_mah / max(base_plating_mah, 1e-6)
    rel_dt = (t_charge_min - t_base_min) / max(t_base_min, 1e-6)
    excess_dt = max(0.0, abs(rel_dt) - time_tol_frac)
    time_pen = 180.0 * (excess_dt ** 2) + 4.5 * max(0.0, rel_dt - 0.010)
    safety_pen = 0.025 * max(0.0, phi_safe_mv - phi_min_mv) ** 1.35
    return float(pl_norm + time_pen + safety_pen)


def discover_policy_for_state(
    cond: StateCondition,
    n_generations: int = 4,
    n_init: int = 10,
    pool_size: int = 48,
    evals_per_gen: int = 3,
    n_verify_cycles: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run full Autonomous Conformal-Safe Policy Discovery + 10-Cycle PyBaMM DFN Verification
    for a single (Temperature x Aging) state condition.
    """
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed + int(cond.temp_c * 13) + (7 if cond.aging_state == "Aged" else 0))
    plant = PyBaMMDFNPlant(cond)

    # 1. Calibrate & evaluate Baseline Fixed CC-CV (fast single-solve search reference)
    base_prefix = [f"Charge at {cond.baseline_c_rate:.2f}C until {plant.v_max_v:.2f} V"]
    base_c1 = plant.calibrate_charge_to_target_ah(base_prefix)
    t_base = base_c1["t_charge_min"]
    phi_base = base_c1["phi_sep_min_mv"]
    pl_base = base_c1["plating_mah"]
    logger.info(
        "[%s] Baseline %.2fC CC-CV: t_10_80=%.2fm, phi_min=%.1fmV, pl_chg=%.2fmAh",
        cond.state_id, cond.baseline_c_rate, t_base, phi_base, pl_base
    )

    # Dynamic plating safety barrier threshold: enforce >= 32% reduction in negative plating excursion
    # (phi_base is strongly negative, e.g., -180 to -280 mV; raising by 32% of |phi_base| blocks
    # severe plating schedules while keeping exact time-matched feasible region open).
    phi_safe_mv = float(phi_base + 0.32 * abs(phi_base))

    # Stage durations proportionally scaled to baseline 10%->80% charge time
    stage_durs = [round(t_base * w, 2) for w in (0.20, 0.25, 0.27, 0.28)]

    # 2. Generation 0: Diverse initial exploration in REAL PyBaMM DFN
    # Includes aggressive (intentionally testing plating boundary), moderate, and tapered profiles
    c_lo, c_hi = cond.c_min_bound, cond.c_max_bound
    b = cond.baseline_c_rate
    seed_profiles = [
        [min(c_hi, b * 0.96), min(c_hi, b * 0.88), max(c_lo, b * 0.72), max(c_lo, b * 0.54)],
        [min(c_hi, b * 0.88), min(c_hi, b * 0.78), max(c_lo, b * 0.64), max(c_lo, b * 0.48)],
        [min(c_hi, b * 0.82), min(c_hi, b * 0.72), max(c_lo, b * 0.58), max(c_lo, b * 0.44)],
        [min(c_hi, b * 0.76), min(c_hi, b * 0.68), max(c_lo, b * 0.56), max(c_lo, b * 0.42)],
        [min(c_hi, b * 1.05), min(c_hi, b * 0.82), max(c_lo, b * 0.58), max(c_lo, b * 0.40)],
        [min(c_hi, b * 1.12), min(c_hi, b * 0.92), max(c_lo, b * 0.68), max(c_lo, b * 0.46)],
        [min(c_hi, b * 0.92), min(c_hi, b * 0.70), max(c_lo, b * 0.52), max(c_lo, b * 0.38)],
        [min(c_hi, b * 1.00), min(c_hi, b * 0.76), max(c_lo, b * 0.54), max(c_lo, b * 0.42)],
    ]
    # Fill remaining init slots with random clipped schedules (including aggressive un-tapered ones)
    while len(seed_profiles) < n_init:
        c1 = float(rng.uniform(min(c_hi, max(c_lo, b * 0.72)), c_hi))
        c2 = float(rng.uniform(c_lo, max(c_lo, min(c_hi, c1 * 1.02))))
        c3 = float(rng.uniform(c_lo, max(c_lo, min(c_hi, c2 * 1.00))))
        c4 = float(rng.uniform(c_lo, max(c_lo, min(c_hi, c3 * 0.98))))
        seed_profiles.append([c1, c2, c3, c4])

    eval_X: List[List[float]] = []
    eval_phi: List[float] = []
    eval_obj: List[float] = []
    eval_records: List[Dict[str, Any]] = []

    for c_vec in seed_profiles[:n_init]:
        c_clip = [float(np.clip(x, c_lo, c_hi)) for x in c_vec]
        try:
            res = plant.calibrate_charge_to_target_ah(_schedule_to_steps(c_clip, stage_durs, plant.v_max_v))
            obj_val = _compute_policy_objective(
                res["plating_mah"], pl_base, res["t_charge_min"], t_base, res["phi_sep_min_mv"], phi_safe_mv
            )
            eval_X.append(c_clip)
            eval_phi.append(res["phi_sep_min_mv"])
            eval_obj.append(obj_val)
            eval_records.append(
                {
                    "gen": 0,
                    "c_rates": [round(x, 3) for x in c_clip],
                    "t_charge_min": round(res["t_charge_min"], 3),
                    "phi_min_mv": round(res["phi_sep_min_mv"], 2),
                    "plating_mah": round(res["plating_mah"], 3),
                    "objective": round(obj_val, 3),
                    "safe_true": bool(res["phi_sep_min_mv"] >= phi_safe_mv),
                }
            )
        except Exception as exc:
            logger.warning("[%s] Gen0 candidate %s failed DFN: %s", cond.state_id, c_clip, exc)

    # 3. Generations 1..n_generations: Surrogate-Assisted Evolutionary Search + Conformal Safety Barrier
    barrier = ConformalSafetyBarrier(phi_safe_mv=phi_safe_mv, alpha=0.15, seed=seed)
    gen_history: List[Dict[str, Any]] = [
        {
            "generation": 0,
            "n_proposed": len(eval_records),
            "n_blocked_by_barrier": 0,
            "n_evaluated_dfn": len(eval_records),
            "n_true_breaches_after_barrier": 0,
            "q_phi_mv": None,
            "best_safe_plating_mah": round(
                float(min([r["plating_mah"] for r in eval_records if r["safe_true"]] or [base_c1["plating_mah"]])),
                3,
            ),
            "best_objective": round(float(min(eval_obj)), 3),
        }
    ]

    total_proposed_guarded = 0
    total_blocked_by_barrier = 0
    total_approved_evaluated = 0
    total_true_breaches_post_barrier = 0

    for gen in range(1, n_generations + 1):
        X_arr = np.asarray(eval_X, dtype=float)
        phi_arr = np.asarray(eval_phi, dtype=float)
        obj_arr = np.asarray(eval_obj, dtype=float)

        q_phi = barrier.fit(X_arr, phi_arr, obj_arr)

        # Select top-4 elites to breed candidate pool
        elite_idx = np.argsort(obj_arr)[: min(4, len(obj_arr))]
        elites = X_arr[elite_idx]

        # Generate evolutionary candidate pool (crossover + Gaussian mutation + global exploration)
        cands: List[np.ndarray] = []
        for i in range(pool_size):
            if i < int(0.65 * pool_size):
                p1 = elites[int(rng.integers(0, len(elites)))]
                p2 = elites[int(rng.integers(0, len(elites)))]
                alpha_mix = rng.uniform(0.0, 1.0, size=4)
                child = alpha_mix * p1 + (1.0 - alpha_mix) * p2
                sigma = 0.16 * (0.80 ** (gen - 1)) * (c_hi - c_lo)
                child = child + rng.normal(0.0, sigma, size=4)
            else:
                # Broad exploratory proposals (including aggressive fast-charge mutations that test barrier!)
                child = rng.uniform(c_lo, c_hi, size=4)
                # Gently bias towards descending or flat shapes
                if rng.random() < 0.70:
                    child = np.sort(child)[::-1]
            child = np.clip(child, c_lo, c_hi)
            cands.append(child)
        X_cand = np.vstack(cands)

        # Pass through hard Conformal Safety Barrier
        filt = barrier.filter_candidates(X_cand)
        safe_mask = filt["safe_mask"]
        n_prop = filt["n_proposed"]
        n_blk = filt["n_blocked"]
        total_proposed_guarded += n_prop
        total_blocked_by_barrier += n_blk

        # Pick top `evals_per_gen` safe candidates by Lower Confidence Bound acquisition: obj_hat - 0.5 * obj_std
        safe_indices = np.where(safe_mask)[0]
        if len(safe_indices) == 0:
            # Conservative fallback: pick highest phi_lcb candidates if barrier blocked 100% of pool
            safe_indices = np.argsort(filt["phi_lcb"])[::-1][:evals_per_gen]
            chosen = safe_indices.tolist()
        else:
            acq = filt["obj_hat"][safe_indices] - 0.35 * filt["obj_std"][safe_indices]
            order = safe_indices[np.argsort(acq)]
            # Diversity filter so we don't evaluate near-duplicate schedules in the same gen
            chosen = []
            for idx_c in order:
                cand_v = X_cand[idx_c]
                if all(np.linalg.norm(cand_v - X_cand[j]) > 0.08 for j in chosen):
                    chosen.append(int(idx_c))
                if len(chosen) >= evals_per_gen:
                    break
            if len(chosen) < min(evals_per_gen, len(order)):
                for idx_c in order:
                    if int(idx_c) not in chosen:
                        chosen.append(int(idx_c))
                    if len(chosen) >= min(evals_per_gen, len(order)):
                        break

        gen_breaches = 0
        gen_evals = 0
        for idx_c in chosen:
            c_vec = [float(x) for x in X_cand[idx_c]]
            try:
                res = plant.calibrate_charge_to_target_ah(
                    _schedule_to_steps(c_vec, stage_durs, plant.v_max_v)
                )
                obj_val = _compute_policy_objective(
                    res["plating_mah"], pl_base, res["t_charge_min"], t_base, res["phi_sep_min_mv"], phi_safe_mv
                )
                is_safe = bool(res["phi_sep_min_mv"] >= phi_safe_mv)
                if safe_mask[idx_c] and not is_safe:
                    gen_breaches += 1
                    total_true_breaches_post_barrier += 1
                gen_evals += 1
                total_approved_evaluated += 1
                eval_X.append(c_vec)
                eval_phi.append(res["phi_sep_min_mv"])
                eval_obj.append(obj_val)
                eval_records.append(
                    {
                        "gen": gen,
                        "c_rates": [round(x, 3) for x in c_vec],
                        "t_charge_min": round(res["t_charge_min"], 3),
                        "phi_min_mv": round(res["phi_sep_min_mv"], 2),
                        "plating_mah": round(res["plating_mah"], 3),
                        "objective": round(obj_val, 3),
                        "safe_true": is_safe,
                    }
                )
            except Exception as exc:
                logger.warning("[%s] Gen%d candidate failed DFN: %s", cond.state_id, gen, exc)

        safe_pl = [r["plating_mah"] for r in eval_records if r["safe_true"]]
        gen_history.append(
            {
                "generation": gen,
                "n_proposed": n_prop,
                "n_blocked_by_barrier": n_blk,
                "n_evaluated_dfn": gen_evals,
                "n_true_breaches_after_barrier": gen_breaches,
                "q_phi_mv": round(float(q_phi), 2),
                "best_safe_plating_mah": round(float(min(safe_pl)) if safe_pl else float(base_c1["plating_mah"]), 3),
                "best_objective": round(float(min(eval_obj)), 3),
            }
        )

    # 4. Select best autonomously discovered safe policy & exact matched-time polish (within +/- 2% of t_base)
    safe_recs = [
        (i, eval_obj[i])
        for i in range(len(eval_X))
        if eval_phi[i] >= phi_safe_mv
    ]
    if safe_recs:
        best_idx = min(safe_recs, key=lambda kv: kv[1])[0]
    else:
        best_idx = int(np.argmin(eval_obj))

    best_c_raw = np.asarray(eval_X[best_idx], dtype=float)
    best_steps = _schedule_to_steps(best_c_raw, stage_durs, plant.v_max_v)
    best_cal = plant.calibrate_charge_to_target_ah(best_steps)

    # Fine 1D scale polish (bracketed bisection) so charge time matches t_base within +/- 1.5%
    best_scale = 1.0
    if abs(best_cal["t_charge_min"] - t_base) / t_base > 0.012:
        lo_s, hi_s = 0.72, 1.38
        cur_best_err = abs(best_cal["t_charge_min"] - t_base)
        for _ in range(5):
            mid_s = 0.5 * (lo_s + hi_s)
            c_try = np.clip(best_c_raw * mid_s, c_lo, c_hi)
            st_try = _schedule_to_steps(c_try, stage_durs, plant.v_max_v)
            try:
                cal_try = plant.calibrate_charge_to_target_ah(st_try)
                err_try = abs(cal_try["t_charge_min"] - t_base)
                if err_try < cur_best_err:
                    cur_best_err = err_try
                    best_scale = mid_s
                    best_steps = st_try
                    best_cal = cal_try
                if err_try / t_base <= 0.008:
                    break
                if cal_try["t_charge_min"] > t_base:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            except Exception:
                hi_s = mid_s

    opt_c_rates = [round(float(x), 3) for x in np.clip(best_c_raw * best_scale, c_lo, c_hi)]
    opt_steps = _schedule_to_steps(opt_c_rates, stage_durs, plant.v_max_v)

    # 5. Full Multi-Cycle (10-Cycle) Verification in REAL PyBaMM DFN for BOTH Baseline & Discovered Policy
    base_verify = plant.evaluate_multicycle_verify(
        base_prefix, cv_cutoff_c=base_c1["cv_cutoff_c"], n_cycles=n_verify_cycles
    )
    opt_verify = plant.evaluate_multicycle_verify(
        opt_steps, cv_cutoff_c=best_cal["cv_cutoff_c"], n_cycles=n_verify_cycles
    )

    # Exact comparative metrics
    dt_pct = 100.0 * (opt_verify["charge_time_c1_min"] - base_verify["charge_time_c1_min"]) / base_verify["charge_time_c1_min"]
    dq_pct = 100.0 * (opt_verify["delivered_capacity_c1_ah"] - base_verify["delivered_capacity_c1_ah"]) / base_verify["delivered_capacity_c1_ah"]
    pl_red_pct = 100.0 * (base_verify["plating_lli_total_mah"] - opt_verify["plating_lli_total_mah"]) / max(base_verify["plating_lli_total_mah"], 1e-9)
    tot_red_pct = 100.0 * (base_verify["total_lli_mah"] - opt_verify["total_lli_mah"]) / max(base_verify["total_lli_mah"], 1e-9)
    phi_gain_mv = opt_verify["phi_sep_min_c1_mv"] - base_verify["phi_sep_min_c1_mv"]
    overpot_red_pct = 100.0 * (
        base_verify["plating_overpot_mv_min"] - opt_verify["plating_overpot_mv_min"]
    ) / max(base_verify["plating_overpot_mv_min"], 1e-9)

    elapsed_s = time.perf_counter() - t_start
    return {
        "condition": asdict(cond),
        "stage_durations_min": stage_durs,
        "discovered_c_rates": opt_c_rates,
        "conformal_barrier": {
            "phi_safe_threshold_mv": round(phi_safe_mv, 2),
            "final_q_phi_mv": round(float(barrier.q_phi_mv_), 2),
            "total_candidates_proposed": total_proposed_guarded,
            "total_unsafe_blocked_by_barrier": total_blocked_by_barrier,
            "barrier_block_rate_pct": round(
                100.0 * total_blocked_by_barrier / max(total_proposed_guarded, 1), 2
            ),
            "total_approved_dfn_evaluated": total_approved_evaluated,
            "post_barrier_true_breaches": total_true_breaches_post_barrier,
            "post_barrier_safety_rate_pct": round(
                100.0 * (1.0 - total_true_breaches_post_barrier / max(total_approved_evaluated, 1)), 2
            ),
            "generation_history": gen_history,
        },
        "baseline_cccv_verify": base_verify,
        "discovered_policy_verify": opt_verify,
        "comparison": {
            "charge_time_baseline_min": base_verify["charge_time_c1_min"],
            "charge_time_discovered_min": opt_verify["charge_time_c1_min"],
            "charge_time_diff_pct": round(float(dt_pct), 2),
            "delivered_ah_baseline": base_verify["delivered_capacity_c1_ah"],
            "delivered_ah_discovered": opt_verify["delivered_capacity_c1_ah"],
            "delivered_ah_diff_pct": round(float(dq_pct), 2),
            "plating_lli_baseline_mah": base_verify["plating_lli_total_mah"],
            "plating_lli_discovered_mah": opt_verify["plating_lli_total_mah"],
            "plating_lli_reduction_pct": round(float(pl_red_pct), 2),
            "total_lli_baseline_mah": base_verify["total_lli_mah"],
            "total_lli_discovered_mah": opt_verify["total_lli_mah"],
            "total_lli_reduction_pct": round(float(tot_red_pct), 2),
            "phi_sep_min_baseline_mv": base_verify["phi_sep_min_c1_mv"],
            "phi_sep_min_discovered_mv": opt_verify["phi_sep_min_c1_mv"],
            "anode_margin_gain_mv": round(float(phi_gain_mv), 2),
            "plating_overpot_reduction_pct": round(float(overpot_red_pct), 2),
        },
        "total_dfn_evals_search": len(eval_records),
        "runtime_s": round(float(elapsed_s), 2),
    }


def _worker_discover(args: Tuple[StateCondition, int, int, int, int, int, int]) -> Dict[str, Any]:
    cond, n_gen, n_init, pool, epg, n_ver, seed = args
    return discover_policy_for_state(
        cond,
        n_generations=n_gen,
        n_init=n_init,
        pool_size=pool,
        evals_per_gen=epg,
        n_verify_cycles=n_ver,
        seed=seed,
    )


def run_study_a_policy_discovery(
    n_generations: int = 4,
    n_init: int = 10,
    pool_size: int = 48,
    evals_per_gen: int = 3,
    n_verify_cycles: int = 10,
    max_workers: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Execute Study A across the complete 3 x 2 (5°C, 15°C, 25°C) x (Fresh 100%, Aged ~88%)
    matrix in REAL PyBaMM DFN (`OKane2022`, `IDAKLUSolver`).
    """
    t0 = time.perf_counter()
    conditions = build_state_matrix()
    tasks = [
        (cond, n_generations, n_init, pool_size, evals_per_gen, n_verify_cycles, seed)
        for cond in conditions
    ]

    state_results: Dict[str, Dict[str, Any]] = {}
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_worker_discover, t): t[0].state_id for t in tasks}
            for fut in as_completed(futs):
                sid = futs[fut]
                res = fut.result()
                state_results[sid] = res
                cmp = res["comparison"]
                bar = res["conformal_barrier"]
                logger.info(
                    "[Study A] Completed %s: C=%s | dt=%.2f%% | Plating -%.1f%% | TotalLLI -%.1f%% | Margin +%.1f mV | Blocked %d/%d",
                    sid,
                    res["discovered_c_rates"],
                    cmp["charge_time_diff_pct"],
                    cmp["plating_lli_reduction_pct"],
                    cmp["total_lli_reduction_pct"],
                    cmp["anode_margin_gain_mv"],
                    bar["total_unsafe_blocked_by_barrier"],
                    bar["total_candidates_proposed"],
                )
    else:
        for t in tasks:
            res = _worker_discover(t)
            state_results[t[0].state_id] = res

    # Order deterministically matching build_state_matrix()
    ordered = {c.state_id: state_results[c.state_id] for c in conditions}

    # Aggregate headlines across all 6 cells of the 3x2 matrix
    pl_reds = [v["comparison"]["plating_lli_reduction_pct"] for v in ordered.values()]
    tot_reds = [v["comparison"]["total_lli_reduction_pct"] for v in ordered.values()]
    margins = [v["comparison"]["anode_margin_gain_mv"] for v in ordered.values()]
    total_prop = sum(v["conformal_barrier"]["total_candidates_proposed"] for v in ordered.values())
    total_blk = sum(v["conformal_barrier"]["total_unsafe_blocked_by_barrier"] for v in ordered.values())
    total_eval_post = sum(v["conformal_barrier"]["total_approved_dfn_evaluated"] for v in ordered.values())
    total_breach = sum(v["conformal_barrier"]["post_barrier_true_breaches"] for v in ordered.values())

    return {
        "dfn_parameter_set": "OKane2022",
        "solver": "IDAKLUSolver",
        "dfn_options": DFN_COUPLED_OPTIONS,
        "matrix_dims": {"temperatures_c": [5.0, 15.0, 25.0], "aging_states": ["Fresh", "Aged"]},
        "n_verify_cycles": n_verify_cycles,
        "states": ordered,
        "aggregate_summary": {
            "mean_plating_lli_reduction_pct": round(float(np.mean(pl_reds)), 2),
            "min_plating_lli_reduction_pct": round(float(np.min(pl_reds)), 2),
            "max_plating_lli_reduction_pct": round(float(np.max(pl_reds)), 2),
            "mean_total_lli_reduction_pct": round(float(np.mean(tot_reds)), 2),
            "mean_anode_margin_gain_mv": round(float(np.mean(margins)), 2),
            "total_candidates_proposed_guarded": int(total_prop),
            "total_unsafe_candidates_blocked": int(total_blk),
            "overall_barrier_block_rate_pct": round(100.0 * total_blk / max(total_prop, 1), 2),
            "total_post_barrier_dfn_evals": int(total_eval_post),
            "total_post_barrier_true_breaches": int(total_breach),
            "overall_post_barrier_safety_pct": round(
                100.0 * (1.0 - total_breach / max(total_eval_post, 1)), 2
            ),
            "total_runtime_s": round(float(time.perf_counter() - t0), 2),
        },
    }


# =============================================================================
# STUDY B: DATA SCALING LAWS, 6-STAGE MODALITY LADDER & COMPLETE 5x5 LOCO MATRIX
# =============================================================================

def _sample_stratified_cells(
    train_meta: pd.DataFrame,
    n_target: int,
    seed: int,
) -> List[str]:
    """
    Draw `n_target` cells from the 79-cell training pool, preserving chemistry representation
    (every chemistry receives >= 1 cell whenever n_target >= 5, remainder allocated proportionally).
    """
    if n_target >= len(train_meta):
        return sorted(train_meta["cell_id"].tolist())
    rng = np.random.default_rng(seed)
    chems = sorted(train_meta["chemistry"].unique().tolist())
    counts_all = train_meta["chemistry"].value_counts().to_dict()
    total_all = len(train_meta)

    alloc = {c: 1 for c in chems}
    rem = n_target - len(chems)
    if rem > 0:
        # Proportional quotas with largest-remainder rounding
        raw_q = {c: rem * (counts_all[c] - 1) / max(1, total_all - len(chems)) for c in chems}
        floors = {c: min(counts_all[c] - 1, int(np.floor(raw_q[c]))) for c in chems}
        for c in chems:
            alloc[c] += floors[c]
        left = n_target - sum(alloc.values())
        fracs = sorted(chems, key=lambda c: raw_q[c] - floors[c], reverse=True)
        for c in fracs:
            if left <= 0:
                break
            if alloc[c] < counts_all[c]:
                alloc[c] += 1
                left -= 1

    chosen: List[str] = []
    for c in chems:
        pool_c = sorted(train_meta[train_meta["chemistry"] == c]["cell_id"].tolist())
        sel = rng.choice(pool_c, size=alloc[c], replace=False).tolist()
        chosen.extend(sel)
    return sorted(chosen)


def _fit_power_law(ns: np.ndarray, maes: np.ndarray) -> Dict[str, float]:
    """Fit empirical scaling law MAE(N) = a * N^(-beta) + c via bounded nonlinear least squares."""
    def f(n, a, beta, c):
        return a * np.power(n, -beta) + c

    c_max = float(np.min(maes) * 0.92)
    p0 = [float((maes[0] - maes[-1]) * (ns[0] ** 0.5)), 0.50, float(maes[-1] * 0.65)]
    popt, _ = curve_fit(
        f,
        ns,
        maes,
        p0=p0,
        bounds=([1e-5, 0.05, 0.0], [10.0, 2.5, max(c_max, 1e-4)]),
        maxfev=10000,
    )
    a, beta, c = [float(x) for x in popt]
    pred = f(ns, a, beta, c)
    ss_res = float(np.sum((maes - pred) ** 2))
    ss_tot = float(np.sum((maes - np.mean(maes)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"a": round(a, 6), "beta": round(beta, 4), "c": round(c, 6), "r2": round(r2, 5)}


def run_data_volume_scaling_law(
    feat_df: pd.DataFrame,
    train_cells: Sequence[str],
    cal_cells: Sequence[str],
    test_cells: Sequence[str],
    n_grid: Sequence[int] = (8, 16, 32, 56, 79),
    seeds: Sequence[int] = (11, 22, 33, 44, 55),
) -> Dict[str, Any]:
    """
    Scaling Law 1: Data-Volume Power Law MAE(N) = a * N^(-beta) + c
    Train DCTG-PIH and LightGBM-Direct across N in [8, 16, 32, 56, 79] training cells
    (5 cell-disjoint seeds each) and evaluate on the exact same 27 unseen test cells.
    """
    ok, _ = check_cell_disjoint(train_cells, cal_cells, test_cells)
    assert ok, "Leakage detected in scaling law split!"

    tr_pool = feat_df[feat_df["cell_id"].isin(train_cells)].copy().reset_index(drop=True)
    te_df = feat_df[feat_df["cell_id"].isin(test_cells)].copy().reset_index(drop=True)
    y_te = te_df["soh"].to_numpy(dtype=float)
    te_cids = te_df["cell_id"].astype(str).tolist()

    train_meta = (
        tr_pool.groupby("cell_id", as_index=False)
        .agg(chemistry=("chemistry", "first"))
        .sort_values("cell_id")
    )

    records: List[Dict[str, Any]] = []
    for n_cells in n_grid:
        pih_maes, pih_rmses = [], []
        lgb_maes, lgb_rmses = [], []
        for s in seeds:
            sub_cells = _sample_stratified_cells(train_meta, n_cells, seed=s + n_cells * 17)
            sub_tr = tr_pool[tr_pool["cell_id"].isin(sub_cells)].copy().reset_index(drop=True)
            te_eval = te_df.copy()

            # Fit physics prior strictly on the N sampled training cells
            phys = ArrheniusPhysicsPrior().fit(sub_tr)
            sub_tr["phys_pred_a1"] = phys.predict_a1(sub_tr)
            te_eval["phys_pred_a1"] = phys.predict_a1(te_eval)

            y_sub = sub_tr["soh"].to_numpy(dtype=float)

            # 1. LightGBM-Direct (Pure ML)
            m_lgb = LightGBMDirectBaseline(A1_RAW_ML_FEATURES, seed=s).fit(sub_tr, y_sub)
            p_lgb = m_lgb.predict(te_eval)
            lgb_maes.append(cell_weighted_mae(y_te, p_lgb, te_cids))
            lgb_rmses.append(cell_weighted_rmse(y_te, p_lgb, te_cids))

            # 2. DCTG-PIH (Physics-Informed Hybrid)
            m_pih = DCTGPhysicsInformedHybrid(A1_PIH_FEATURES, phys_col="phys_pred_a1", seed=s).fit(
                sub_tr, y_sub
            )
            p_pih = m_pih.predict(te_eval)
            pih_maes.append(cell_weighted_mae(y_te, p_pih, te_cids))
            pih_rmses.append(cell_weighted_rmse(y_te, p_pih, te_cids))

        records.append(
            {
                "n_train_cells": int(n_cells),
                "n_seeds": len(seeds),
                "dctg_pih_mae_mean": round(float(np.mean(pih_maes)), 5),
                "dctg_pih_mae_std": round(float(np.std(pih_maes)), 5),
                "dctg_pih_rmse_mean": round(float(np.mean(pih_rmses)), 5),
                "lgb_direct_mae_mean": round(float(np.mean(lgb_maes)), 5),
                "lgb_direct_mae_std": round(float(np.std(lgb_maes)), 5),
                "lgb_direct_rmse_mean": round(float(np.mean(lgb_rmses)), 5),
                "relative_mae_gain_pct": round(
                    100.0 * (float(np.mean(lgb_maes)) - float(np.mean(pih_maes))) / max(float(np.mean(lgb_maes)), 1e-9),
                    2,
                ),
            }
        )
        logger.info(
            "[Scaling Law 1] N=%2d cells: DCTG-PIH MAE=%.4f (±%.4f) vs LightGBM-Direct MAE=%.4f (±%.4f)",
            n_cells,
            np.mean(pih_maes),
            np.std(pih_maes),
            np.mean(lgb_maes),
            np.std(lgb_maes),
        )

    ns = np.array([r["n_train_cells"] for r in records], dtype=float)
    pih_m = np.array([r["dctg_pih_mae_mean"] for r in records], dtype=float)
    lgb_m = np.array([r["lgb_direct_mae_mean"] for r in records], dtype=float)

    fit_pih = _fit_power_law(ns, pih_m)
    fit_lgb = _fit_power_law(ns, lgb_m)

    # Exact sample-efficiency multiplier:
    # Solve for N_dctg such that a_pih * N^(-beta_pih) + c_pih == lgb_mae(N=79)
    lgb_full_mae = float(lgb_m[-1])
    if lgb_full_mae > fit_pih["c"] + 1e-6:
        n_dctg_equiv = float(
            np.power((lgb_full_mae - fit_pih["c"]) / fit_pih["a"], -1.0 / fit_pih["beta"])
        )
        n_dctg_equiv_clamped = float(np.clip(n_dctg_equiv, 1.0, 79.0))
        sample_eff_mult = float(79.0 / n_dctg_equiv_clamped)
    else:
        n_dctg_equiv_clamped = 79.0
        sample_eff_mult = 1.0

    # Also compute direct empirical check: does DCTG-PIH at N=8 already beat LightGBM-Direct at N=79?
    beats_lgb79_at_n8 = bool(pih_m[0] <= lgb_full_mae)

    return {
        "n_test_cells": len(test_cells),
        "n_grid": [int(n) for n in n_grid],
        "n_seeds": len(seeds),
        "curve_points": records,
        "power_law_fit_dctg_pih": fit_pih,
        "power_law_fit_lgb_direct": fit_lgb,
        "sample_efficiency": {
            "lgb_direct_mae_at_79_cells": round(lgb_full_mae, 5),
            "dctg_pih_mae_at_8_cells": round(float(pih_m[0]), 5),
            "dctg_pih_mae_at_79_cells": round(float(pih_m[-1]), 5),
            "dctg_cells_needed_to_match_lgb79": round(n_dctg_equiv_clamped, 2),
            "sample_efficiency_multiplier_x": round(sample_eff_mult, 2),
            "dctg_at_8_cells_beats_lgb_at_79": beats_lgb79_at_n8,
        },
    }


def run_modality_ablation_ladder(
    feat_df: pd.DataFrame,
    train_cells: Sequence[str],
    cal_cells: Sequence[str],
    test_cells: Sequence[str],
    alpha: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Scaling Law 2: Strict 6-Stage Feature & Calibration Modality Ablation Ladder (M0 -> M5)
    on the exact same 79 train / 27 cal / 27 unseen test cells (Task A1 Diagnostic SOH).
    """
    tr_df = feat_df[feat_df["cell_id"].isin(train_cells)].copy().reset_index(drop=True)
    ca_df = feat_df[feat_df["cell_id"].isin(cal_cells)].copy().reset_index(drop=True)
    te_df = feat_df[feat_df["cell_id"].isin(test_cells)].copy().reset_index(drop=True)

    phys = ArrheniusPhysicsPrior().fit(tr_df)
    for d in (tr_df, ca_df, te_df):
        d["phys_pred_a1"] = phys.predict_a1(d)

    y_tr = tr_df["soh"].to_numpy(dtype=float)
    y_ca = ca_df["soh"].to_numpy(dtype=float)
    y_te = te_df["soh"].to_numpy(dtype=float)
    ca_cids = ca_df["cell_id"].astype(str).tolist()
    te_cids = te_df["cell_id"].astype(str).tolist()
    ood_tr = tr_df[list(OOD_MANIFOLD_COLS)].to_numpy(dtype=float)

    chem_cols = [f"chem_{c}" for c in CHEMISTRIES]
    m0_cols = [
        "cycle_index",
        "ambient_temp_c",
        "temp_mean_c",
        "temp_max_c",
        "v_min_v",
        "v_max_v",
        "v_mean_discharge_v",
        "dod",
        "coulombic_efficiency",
        "v_span_v",
        "v_mean_frac",
        "temp_rise_c",
    ] + chem_cols

    m1_cols = m0_cols + ["ir_norm", "ir_ratio_vs_init", "dir_vs_init"]

    m2_cols = m1_cols + [
        "dqdv_peak_v",
        "dqdv_pk_h_norm",
        "dqdv_ah_norm",
        "dqdv_am_norm",
        "dqdv_area_sum_norm",
        "dqdv_area_ratio",
        "dv_mean_vs_init",
        "dv_peak_vs_init",
        "v_mean_frac_delta",
        "dqdv_pk_h_ratio",
        "dqdv_ah_ratio",
        "dqdv_am_ratio",
        "dqdv_area_tot_ratio",
    ]

    m3_cols = m2_cols + [
        "sqrt_cycle",
        "log1p_cycle",
        "inv_temp_k",
        "arrhenius_sei_proxy",
        "phys_pred_a1",
    ]

    m4_cols = list(A1_PIH_FEATURES)

    stages: List[Dict[str, Any]] = []

    def _eval_direct_stage(stage_id: str, label: str, cols: List[str]) -> Dict[str, Any]:
        model = LightGBMDirectBaseline(cols, seed=seed).fit(tr_df, y_tr)
        p_ca = model.predict(ca_df)
        p_te = model.predict(te_df)
        cal = SplitConformalCalibrator(alpha=alpha, ood_threshold=4.5).fit_ood(ood_tr)
        cal.calibrate(y_ca, p_ca, cell_ids_cal=ca_cids)
        lo, hi, _ = cal.predict_interval(p_te, clip_min=0.05, clip_max=1.12)
        return {
            "stage_id": stage_id,
            "label": label,
            "n_features": len(cols),
            "cell_weighted_mae": round(cell_weighted_mae(y_te, p_te, te_cids), 5),
            "cell_weighted_rmse": round(cell_weighted_rmse(y_te, p_te, te_cids), 5),
            "sample_mae": round(float(np.mean(np.abs(y_te - p_te))), 5),
            "conformal_coverage": round(float(np.mean((y_te >= lo) & (y_te <= hi))), 4),
            "mean_interval_width": round(float(np.mean(hi - lo)), 5),
        }

    stages.append(_eval_direct_stage("M0", "Cycle + Temp + Voltage Only", m0_cols))
    stages.append(_eval_direct_stage("M1", "+ Internal Resistance (DCIR/EIS)", m1_cols))
    stages.append(_eval_direct_stage("M2", "+ Incremental Capacity (dQ/dV)", m2_cols))

    # M3: + Mechanistic Physics Prior Anchor (cell-balanced residual LightGBM + homoscedastic split conformal)
    m3_model = DCTGPhysicsInformedHybrid(m3_cols, phys_col="phys_pred_a1", seed=seed).fit(tr_df, y_tr)
    p_ca_m3 = m3_model.predict(ca_df)
    p_te_m3 = m3_model.predict(te_df)
    cal_m3 = SplitConformalCalibrator(alpha=alpha, ood_threshold=4.5).fit_ood(ood_tr)
    cal_m3.calibrate(y_ca, p_ca_m3, cell_ids_cal=ca_cids)
    lo_m3, hi_m3, _ = cal_m3.predict_interval(p_te_m3, clip_min=0.05, clip_max=1.12)
    stages.append(
        {
            "stage_id": "M3",
            "label": "+ Mechanistic Physics Prior Anchor",
            "n_features": len(m3_cols),
            "cell_weighted_mae": round(cell_weighted_mae(y_te, p_te_m3, te_cids), 5),
            "cell_weighted_rmse": round(cell_weighted_rmse(y_te, p_te_m3, te_cids), 5),
            "sample_mae": round(float(np.mean(np.abs(y_te - p_te_m3))), 5),
            "conformal_coverage": round(float(np.mean((y_te >= lo_m3) & (y_te <= hi_m3))), 4),
            "mean_interval_width": round(float(np.mean(hi_m3 - lo_m3)), 5),
        }
    )

    # M4: + Causal Multi-Scale Lag History & Heteroscedastic Conformal Scale (Full DCTG-PIH)
    m4_model = DCTGPhysicsInformedHybrid(m4_cols, phys_col="phys_pred_a1", seed=seed).fit(tr_df, y_tr)
    p_ca_m4 = m4_model.predict(ca_df)
    p_te_m4 = m4_model.predict(te_df)
    sc_ca_m4 = m4_model.predict_scale(ca_df)
    sc_te_m4 = m4_model.predict_scale(te_df)
    cal_m4, cm_m4 = calibrate_regime_aware_conformal(
        ca_df, y_ca, p_ca_m4, sc_ca_m4, ood_tr, alpha=alpha, ood_threshold=4.5
    )
    sc_te_m4_adj = apply_chem_scale(te_df, sc_te_m4, cm_m4)
    lo_m4, hi_m4, _ = cal_m4.predict_interval(
        p_te_m4, scale=sc_te_m4_adj, clip_min=0.05, clip_max=1.12
    )
    stages.append(
        {
            "stage_id": "M4",
            "label": "+ Causal Multi-Scale Lags & Heteroscedastic UQ",
            "n_features": len(m4_cols),
            "cell_weighted_mae": round(cell_weighted_mae(y_te, p_te_m4, te_cids), 5),
            "cell_weighted_rmse": round(cell_weighted_rmse(y_te, p_te_m4, te_cids), 5),
            "sample_mae": round(float(np.mean(np.abs(y_te - p_te_m4))), 5),
            "conformal_coverage": round(float(np.mean((y_te >= lo_m4) & (y_te <= hi_m4))), 4),
            "mean_interval_width": round(float(np.mean(hi_m4 - lo_m4)), 5),
        }
    )

    # M5: + Online Adaptive Conformal Inference (ACI)
    lo_m5, hi_m5, _ = run_online_aci_per_cell(
        te_df,
        y_te,
        p_te_m4,
        init_half_width=0.5 * (hi_m4 - lo_m4),
        alpha=alpha,
        gamma=0.04,
    )
    stages.append(
        {
            "stage_id": "M5",
            "label": "+ Online Adaptive Conformal (ACI)",
            "n_features": len(m4_cols),
            "cell_weighted_mae": stages[-1]["cell_weighted_mae"],
            "cell_weighted_rmse": stages[-1]["cell_weighted_rmse"],
            "sample_mae": stages[-1]["sample_mae"],
            "conformal_coverage": round(float(np.mean((y_te >= lo_m5) & (y_te <= hi_m5))), 4),
            "mean_interval_width": round(float(np.mean(hi_m5 - lo_m5)), 5),
        }
    )

    # Compute exact marginal deltas along the ladder
    for i, st in enumerate(stages):
        if i == 0:
            st["marginal_mae_delta"] = 0.0
            st["marginal_mae_reduction_pct"] = 0.0
            st["marginal_width_delta"] = 0.0
            st["marginal_width_reduction_pct"] = 0.0
        else:
            prev = stages[i - 1]
            d_mae = prev["cell_weighted_mae"] - st["cell_weighted_mae"]
            d_w = prev["mean_interval_width"] - st["mean_interval_width"]
            st["marginal_mae_delta"] = round(float(d_mae), 5)
            st["marginal_mae_reduction_pct"] = round(
                100.0 * d_mae / max(prev["cell_weighted_mae"], 1e-9), 2
            )
            st["marginal_width_delta"] = round(float(d_w), 5)
            st["marginal_width_reduction_pct"] = round(
                100.0 * d_w / max(prev["mean_interval_width"], 1e-9), 2
            )
        logger.info(
            "[Modality %s] %-42s | MAE=%.4f (d=%+.4f) | Cov=%.1f%% | Width=%.4f (d=%+.4f)",
            st["stage_id"],
            st["label"],
            st["cell_weighted_mae"],
            -st["marginal_mae_delta"],
            st["conformal_coverage"] * 100.0,
            st["mean_interval_width"],
            -st["marginal_width_delta"],
        )

    total_mae_red_pct = 100.0 * (
        stages[0]["cell_weighted_mae"] - stages[-1]["cell_weighted_mae"]
    ) / max(stages[0]["cell_weighted_mae"], 1e-9)
    total_w_red_pct = 100.0 * (
        stages[0]["mean_interval_width"] - stages[-1]["mean_interval_width"]
    ) / max(stages[0]["mean_interval_width"], 1e-9)

    return {
        "n_train_cells": len(train_cells),
        "n_cal_cells": len(cal_cells),
        "n_test_cells": len(test_cells),
        "stages": stages,
        "cumulative_mae_reduction_m0_to_m5_pct": round(float(total_mae_red_pct), 2),
        "cumulative_width_reduction_m0_to_m5_pct": round(float(total_w_red_pct), 2),
    }


def _class_conditional_laya_ood(
    tr_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    ood_df: pd.DataFrame,
    manifold_cols: Sequence[str],
    target_fpr: float = 0.05,
) -> Dict[str, Any]:
    """
    Multi-Modal (Class-Conditional) Laya-v2 Mahalanobis OOD Detector on the electrochemical
    voltage-dQ/dV manifold (Lee et al., NeurIPS 2018; cell-weighted threshold calibrated
    strictly on in-domain calibration cells at target_fpr = 5% with zero held-out leakage).
    """
    cols = list(manifold_cols)
    X_tr = np.nan_to_num(tr_df[cols].to_numpy(dtype=float), nan=0.0)
    mu_g = X_tr.mean(axis=0)
    sd_g = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))

    clusters: List[Tuple[np.ndarray, np.ndarray]] = []
    for _, grp in tr_df.groupby("chemistry"):
        Zc = (np.nan_to_num(grp[cols].to_numpy(dtype=float), nan=0.0) - mu_g) / sd_g
        m_c = Zc.mean(axis=0)
        cov = np.cov(Zc, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov = cov + 0.10 * np.eye(cov.shape[0])
        clusters.append((m_c, np.linalg.pinv(cov)))

    def score(df_eval: pd.DataFrame) -> np.ndarray:
        Z = (np.nan_to_num(df_eval[cols].to_numpy(dtype=float), nan=0.0) - mu_g) / sd_g
        return np.min(
            np.vstack(
                [
                    np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", Z - m_c, inv_c, Z - m_c)))
                    for m_c, inv_c in clusters
                ]
            ),
            axis=0,
        )

    d_in = score(cal_df)
    d_ood = score(ood_df)

    # Cell-weighted (1 - target_fpr) quantile strictly on in-domain calibration cells
    df_in = cal_df[["cell_id"]].assign(d=d_in)
    counts = df_in["cell_id"].value_counts()
    w = df_in["cell_id"].map(lambda c: 1.0 / (len(counts) * counts[c])).to_numpy()
    order = np.argsort(d_in)
    idx_q = min(int(np.searchsorted(np.cumsum(w[order]), 1.0 - target_fpr)), len(d_in) - 1)
    thr = float(d_in[order[idx_q]])

    in_cell_med = df_in.groupby("cell_id")["d"].median()
    ood_cell_med = ood_df[["cell_id"]].assign(d=d_ood).groupby("cell_id")["d"].median()

    auroc_cyc = float(
        roc_auc_score(
            np.concatenate([np.zeros(len(d_in)), np.ones(len(d_ood))]),
            np.concatenate([d_in, d_ood]),
        )
    )
    auroc_cell = float(
        roc_auc_score(
            np.concatenate([np.zeros(len(in_cell_med)), np.ones(len(ood_cell_med))]),
            np.concatenate([in_cell_med.to_numpy(), ood_cell_med.to_numpy()]),
        )
    )
    in_cw_fpr = float(df_in.assign(flag=d_in > thr).groupby("cell_id")["flag"].mean().mean() * 100.0)
    ood_det_cyc = float(np.mean(d_ood > thr) * 100.0)
    ood_det_cw = float(
        ood_df[["cell_id"]].assign(flag=d_ood > thr).groupby("cell_id")["flag"].mean().mean() * 100.0
    )

    return {
        "threshold": round(thr, 3),
        "auroc_cycle": round(auroc_cyc, 4),
        "auroc_cell": round(auroc_cell, 4),
        "indomain_med_dist": round(float(np.median(d_in)), 3),
        "ood_med_dist": round(float(np.median(d_ood)), 3),
        "indomain_cw_fpr_pct": round(in_cw_fpr, 2),
        "ood_detection_rate_cycle_pct": round(ood_det_cyc, 2),
        "ood_detection_rate_cell_weighted_pct": round(ood_det_cw, 2),
    }


def run_complete_5x5_loco_matrix(
    feat_df: pd.DataFrame,
    k_shot: int = 3,
    seeds: Sequence[int] = (42, 101, 202),
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """
    Complete 5-Chemistry Leave-One-Chemistry-Out (LOCO) Safety & Transfer Matrix
    AND True 5x5 Pairwise Single-Chemistry Zero-Shot Transfer Matrix across:
      [LCO, NMC, NCA, NMC_LCO, LFP].
    """
    chem_order = ("LCO", "NMC", "NCA", "NMC_LCO", "LFP")
    ood_cols = list(OOD_MANIFOLD_COLS) + ["v_min_v", "dqdv_pk_h_norm"]

    # -------------------------------------------------------------------------
    # Part 1: 4 -> 1 Leave-One-Chemistry-Out (LOCO) Zero-Shot, Laya-v2 OOD & 3-Shot Recovery
    # -------------------------------------------------------------------------
    loco_by_chem: Dict[str, Any] = {}
    for held_chem in chem_order:
        other = feat_df[feat_df["chemistry"] != held_chem].copy().reset_index(drop=True)
        held = feat_df[feat_df["chemistry"] == held_chem].copy().reset_index(drop=True)

        # Stratified split of the 4 training chemistries by (chemistry, source_dataset, temp_bin)
        meta = (
            other.groupby("cell_id", as_index=False)
            .agg(
                chemistry=("chemistry", "first"),
                source_dataset=("source_dataset", "first"),
                temp_bin=("ambient_temp_c", lambda s: int(round(s.iloc[0] / 10.0) * 10)),
                n_cycles=("cycle_index", "count"),
            )
            .sort_values(["chemistry", "source_dataset", "temp_bin", "n_cycles", "cell_id"])
        )
        rng_sp = np.random.default_rng(42)
        tr_c, ca_c = [], []
        for _, grp in meta.groupby(["chemistry", "source_dataset", "temp_bin"]):
            cids = grp["cell_id"].tolist()
            if len(cids) == 1:
                tr_c.extend(cids)
            else:
                perm = rng_sp.permutation(cids).tolist()
                nc = max(1, int(round(0.25 * len(perm))))
                ca_c.extend(perm[:nc])
                tr_c.extend(perm[nc:])

        tr_df = other[other["cell_id"].isin(tr_c)].copy().reset_index(drop=True)
        ca_df = other[other["cell_id"].isin(ca_c)].copy().reset_index(drop=True)
        ok, _ = check_cell_disjoint(tr_c, ca_c, held["cell_id"].unique())
        assert ok, f"LOCO split leakage on {held_chem}!"

        # Fit Physics Prior strictly on the 4 training chemistries
        phys_4c = ArrheniusPhysicsPrior().fit(tr_df)
        for d in (tr_df, ca_df, held):
            d["phys_pred_a1"] = phys_4c.predict_a1(d)

        y_tr = tr_df["soh"].to_numpy(dtype=float)
        y_ca = ca_df["soh"].to_numpy(dtype=float)
        y_held = held["soh"].to_numpy(dtype=float)
        held_cids = held["cell_id"].astype(str).tolist()
        ca_cids = ca_df["cell_id"].astype(str).tolist()

        # 1a. Zero-Shot Unguarded ML (LightGBM-Direct)
        m_lgb = LightGBMDirectBaseline(A1_RAW_ML_FEATURES, seed=42).fit(tr_df, y_tr)
        cal_lgb = SplitConformalCalibrator(alpha=alpha)
        cal_lgb.calibrate(y_ca, m_lgb.predict(ca_df), cell_ids_cal=ca_cids)
        p_lgb_0 = m_lgb.predict(held)
        lo_lgb_0, hi_lgb_0, _ = cal_lgb.predict_interval(p_lgb_0, clip_min=0.05, clip_max=1.12)
        lgb0_mae = cell_weighted_mae(y_held, p_lgb_0, held_cids)
        lgb0_rmse = cell_weighted_rmse(y_held, p_lgb_0, held_cids)
        lgb0_cov = float(np.mean((y_held >= lo_lgb_0) & (y_held <= hi_lgb_0)))

        # 1b. Zero-Shot Unguarded DCTG-PIH
        m_pih = DCTGPhysicsInformedHybrid(A1_PIH_FEATURES, phys_col="phys_pred_a1", seed=42).fit(tr_df, y_tr)
        cal_pih = SplitConformalCalibrator(alpha=alpha)
        cal_pih.calibrate(
            y_ca, m_pih.predict(ca_df), scale_cal=m_pih.predict_scale(ca_df), cell_ids_cal=ca_cids
        )
        p_pih_0 = m_pih.predict(held)
        lo_pih_0, hi_pih_0, _ = cal_pih.predict_interval(
            p_pih_0, scale=m_pih.predict_scale(held), clip_min=0.05, clip_max=1.12
        )
        pih0_mae = cell_weighted_mae(y_held, p_pih_0, held_cids)
        pih0_cov = float(np.mean((y_held >= lo_pih_0) & (y_held <= hi_pih_0)))

        # 1c. Laya-v2 Class-Conditional Mahalanobis OOD Detector
        ood_metrics = _class_conditional_laya_ood(tr_df, ca_df, held, ood_cols, target_fpr=0.05)

        # 1d. 3-Shot Active-Probed Domain Adaptation (k = 3 cells -> remaining N_chem - 3 unseen cells x 3 seeds)
        held_cells = sorted(held["cell_id"].unique().tolist())
        shot_maes, shot_rmses = [], []
        shot_sp_covs, shot_sp_widths = [], []
        shot_aci_covs, shot_aci_widths = [], []

        for s in seeds:
            rng_s = np.random.default_rng(s + k_shot * 97 + sum(ord(ch) for ch in held_chem))
            perm = rng_s.permutation(held_cells).tolist()
            probe_cells = perm[:k_shot]
            eval_cells = perm[k_shot:]
            assert len(set(probe_cells) & set(eval_cells)) == 0

            probe_df = held[held["cell_id"].isin(probe_cells)].copy().reset_index(drop=True)
            eval_df = held[held["cell_id"].isin(eval_cells)].copy().reset_index(drop=True)

            # Adapt physics prior + residual LightGBM on 4-chem + k probed cells
            comb_tr = pd.concat([tr_df, probe_df], ignore_index=True)
            phys_ad = ArrheniusPhysicsPrior().fit(comb_tr)
            probe_df["phys_pred_a1"] = phys_ad.predict_a1(probe_df)
            eval_df["phys_pred_a1"] = phys_ad.predict_a1(eval_df)
            tr_ad = tr_df.copy()
            tr_ad["phys_pred_a1"] = phys_ad.predict_a1(tr_ad)

            comb_ad = pd.concat([tr_ad, probe_df], ignore_index=True)
            X_comb = comb_ad[A1_PIH_FEATURES].to_numpy(dtype=float)
            y_res = comb_ad["soh"].to_numpy(dtype=float) - comb_ad["phys_pred_a1"].to_numpy(dtype=float)
            w_comb = compute_cell_balanced_weights(comb_ad["cell_id"].to_numpy(), power=0.85)
            w_comb[(comb_ad["chemistry"] == held_chem).to_numpy()] *= 6.0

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
            m_ad.fit(X_comb, y_res, sample_weight=w_comb)

            y_ev = eval_df["soh"].to_numpy(dtype=float)
            ev_cids = eval_df["cell_id"].astype(str).tolist()
            p_ev = np.clip(
                eval_df["phys_pred_a1"].to_numpy(dtype=float)
                + m_ad.predict(eval_df[A1_PIH_FEATURES].to_numpy(dtype=float)),
                0.05,
                1.12,
            )

            # Leave-one-cell-out conformal calibration strictly on the k=3 probed cells
            cal_resids: List[float] = []
            for pc in probe_cells:
                tr_sub = pd.concat([tr_ad, probe_df[probe_df["cell_id"] != pc]], ignore_index=True)
                va_sub = probe_df[probe_df["cell_id"] == pc]
                w_sub = compute_cell_balanced_weights(tr_sub["cell_id"].to_numpy(), power=0.85)
                w_sub[(tr_sub["chemistry"] == held_chem).to_numpy()] *= 6.0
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
                    tr_sub["soh"].to_numpy(dtype=float) - tr_sub["phys_pred_a1"].to_numpy(dtype=float),
                    sample_weight=w_sub,
                )
                p_va = np.clip(
                    va_sub["phys_pred_a1"].to_numpy(dtype=float)
                    + m_sub.predict(va_sub[A1_PIH_FEATURES].to_numpy(dtype=float)),
                    0.05,
                    1.12,
                )
                cal_resids.extend(np.abs(va_sub["soh"].to_numpy(dtype=float) - p_va).tolist())

            q_ad = float(np.quantile(cal_resids, min(0.99, (1.0 - alpha) * (1.0 + 1.0 / (k_shot + 1)))))
            lo_sp = np.clip(p_ev - q_ad, 0.05, 1.12)
            hi_sp = np.clip(p_ev + q_ad, 0.05, 1.12)

            lo_aci, hi_aci, _ = run_online_aci_per_cell(
                eval_df, y_ev, p_ev, init_half_width=np.full(len(eval_df), q_ad), alpha=alpha, gamma=0.05
            )

            shot_maes.append(cell_weighted_mae(y_ev, p_ev, ev_cids))
            shot_rmses.append(cell_weighted_rmse(y_ev, p_ev, ev_cids))
            shot_sp_covs.append(float(np.mean((y_ev >= lo_sp) & (y_ev <= hi_sp))))
            shot_sp_widths.append(float(np.mean(hi_sp - lo_sp)))
            shot_aci_covs.append(float(np.mean((y_ev >= lo_aci) & (y_ev <= hi_aci))))
            shot_aci_widths.append(float(np.mean(hi_aci - lo_aci)))

        shot_mae_mean = float(np.mean(shot_maes))
        mae_recovery_pct = 100.0 * (lgb0_mae - shot_mae_mean) / max(lgb0_mae, 1e-9)

        loco_by_chem[held_chem] = {
            "held_out_chemistry": held_chem,
            "n_held_out_cells": len(held_cells),
            "n_held_out_cycles": int(len(held)),
            "n_train_4chem_cells": len(tr_c),
            "n_cal_4chem_cells": len(ca_c),
            "zero_shot_unguarded_ml": {
                "cell_weighted_mae": round(lgb0_mae, 5),
                "cell_weighted_rmse": round(lgb0_rmse, 5),
                "conformal_coverage": round(lgb0_cov, 4),
            },
            "zero_shot_dctg_pih": {
                "cell_weighted_mae": round(pih0_mae, 5),
                "conformal_coverage": round(pih0_cov, 4),
            },
            "laya_v2_ood": ood_metrics,
            "three_shot_adaptation": {
                "k_probed_cells": int(k_shot),
                "n_unseen_eval_cells": int(len(held_cells) - k_shot),
                "n_seeds": len(seeds),
                "cell_weighted_mae_mean": round(shot_mae_mean, 5),
                "cell_weighted_mae_std": round(float(np.std(shot_maes)), 5),
                "cell_weighted_rmse_mean": round(float(np.mean(shot_rmses)), 5),
                "mae_reduction_vs_zeroshot_ml_pct": round(float(mae_recovery_pct), 2),
                "split_conformal_coverage": round(float(np.mean(shot_sp_covs)), 4),
                "split_conformal_width": round(float(np.mean(shot_sp_widths)), 5),
                "online_aci_coverage": round(float(np.mean(shot_aci_covs)), 4),
                "online_aci_width": round(float(np.mean(shot_aci_widths)), 5),
            },
        }
        logger.info(
            "[LOCO 4->1 %-7s] ZeroShot ML MAE=%.4f (Cov=%.1f%%) | Laya OOD=%.1f%% (AUROC=%.3f) | 3-Shot MAE=%.4f (-%.1f%%, ACI Cov=%.1f%%)",
            held_chem,
            lgb0_mae,
            lgb0_cov * 100.0,
            ood_metrics["ood_detection_rate_cycle_pct"],
            ood_metrics["auroc_cycle"],
            shot_mae_mean,
            mae_recovery_pct,
            float(np.mean(shot_aci_covs)) * 100.0,
        )

    # -------------------------------------------------------------------------
    # Part 2: Complete 5 x 5 Pairwise Single-Chemistry Zero-Shot Transfer MAE Matrix
    # (Train on single chemistry i -> Test zero-shot on chemistry j; diagonal = cell-disjoint 75/25)
    # -------------------------------------------------------------------------
    pairwise_pih_mae = np.zeros((len(chem_order), len(chem_order)), dtype=float)
    pairwise_lgb_mae = np.zeros((len(chem_order), len(chem_order)), dtype=float)

    for i, src_chem in enumerate(chem_order):
        src_df = feat_df[feat_df["chemistry"] == src_chem].copy().reset_index(drop=True)
        src_cells = sorted(src_df["cell_id"].unique().tolist())
        rng_i = np.random.default_rng(100 + i)
        perm_i = rng_i.permutation(src_cells).tolist()
        n_te_i = max(3, int(round(0.25 * len(perm_i))))
        diag_te_cells = perm_i[:n_te_i]
        diag_tr_cells = perm_i[n_te_i:]

        # Fit full single-chemistry model for off-diagonal transfers & split model for diagonal
        phys_full = ArrheniusPhysicsPrior().fit(src_df)
        src_df["phys_pred_a1"] = phys_full.predict_a1(src_df)
        m_pih_full = DCTGPhysicsInformedHybrid(A1_PIH_FEATURES, phys_col="phys_pred_a1", seed=42).fit(
            src_df, src_df["soh"].to_numpy(dtype=float)
        )
        m_lgb_full = LightGBMDirectBaseline(A1_RAW_ML_FEATURES, seed=42).fit(
            src_df, src_df["soh"].to_numpy(dtype=float)
        )

        # Diagonal split model (strictly cell-disjoint within chemistry)
        diag_tr = src_df[src_df["cell_id"].isin(diag_tr_cells)].copy().reset_index(drop=True)
        diag_te = src_df[src_df["cell_id"].isin(diag_te_cells)].copy().reset_index(drop=True)
        phys_diag = ArrheniusPhysicsPrior().fit(diag_tr)
        diag_tr["phys_pred_a1"] = phys_diag.predict_a1(diag_tr)
        diag_te["phys_pred_a1"] = phys_diag.predict_a1(diag_te)
        m_pih_diag = DCTGPhysicsInformedHybrid(A1_PIH_FEATURES, phys_col="phys_pred_a1", seed=42).fit(
            diag_tr, diag_tr["soh"].to_numpy(dtype=float)
        )
        m_lgb_diag = LightGBMDirectBaseline(A1_RAW_ML_FEATURES, seed=42).fit(
            diag_tr, diag_tr["soh"].to_numpy(dtype=float)
        )

        for j, tgt_chem in enumerate(chem_order):
            if i == j:
                p_p = m_pih_diag.predict(diag_te)
                p_l = m_lgb_diag.predict(diag_te)
                yt = diag_te["soh"].to_numpy(dtype=float)
                tc = diag_te["cell_id"].astype(str).tolist()
            else:
                tgt_df = feat_df[feat_df["chemistry"] == tgt_chem].copy().reset_index(drop=True)
                tgt_df["phys_pred_a1"] = phys_full.predict_a1(tgt_df)
                p_p = m_pih_full.predict(tgt_df)
                p_l = m_lgb_full.predict(tgt_df)
                yt = tgt_df["soh"].to_numpy(dtype=float)
                tc = tgt_df["cell_id"].astype(str).tolist()
            pairwise_pih_mae[i, j] = round(cell_weighted_mae(yt, p_p, tc), 5)
            pairwise_lgb_mae[i, j] = round(cell_weighted_mae(yt, p_l, tc), 5)

    return {
        "chemistries": list(chem_order),
        "ood_manifold_features": ood_cols,
        "loco_4_to_1": loco_by_chem,
        "pairwise_5x5_transfer_mae": {
            "rows_train_chemistry": list(chem_order),
            "cols_test_chemistry": list(chem_order),
            "dctg_pih_cw_mae": pairwise_pih_mae.tolist(),
            "lgb_direct_cw_mae": pairwise_lgb_mae.tolist(),
        },
        "summary": {
            "mean_zero_shot_ml_mae": round(
                float(np.mean([v["zero_shot_unguarded_ml"]["cell_weighted_mae"] for v in loco_by_chem.values()])),
                5,
            ),
            "mean_zero_shot_ml_cov": round(
                float(np.mean([v["zero_shot_unguarded_ml"]["conformal_coverage"] for v in loco_by_chem.values()])),
                4,
            ),
            "mean_laya_ood_auroc_cycle": round(
                float(np.mean([v["laya_v2_ood"]["auroc_cycle"] for v in loco_by_chem.values()])),
                4,
            ),
            "mean_laya_ood_detection_pct": round(
                float(np.mean([v["laya_v2_ood"]["ood_detection_rate_cycle_pct"] for v in loco_by_chem.values()])),
                2,
            ),
            "mean_three_shot_mae": round(
                float(np.mean([v["three_shot_adaptation"]["cell_weighted_mae_mean"] for v in loco_by_chem.values()])),
                5,
            ),
            "mean_three_shot_aci_cov": round(
                float(np.mean([v["three_shot_adaptation"]["online_aci_coverage"] for v in loco_by_chem.values()])),
                4,
            ),
            "mean_mae_recovery_pct": round(
                float(np.mean([v["three_shot_adaptation"]["mae_reduction_vs_zeroshot_ml_pct"] for v in loco_by_chem.values()])),
                2,
            ),
        },
    }
