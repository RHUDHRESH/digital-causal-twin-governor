"""
BOLD BET #1 — Zero-Teardown Virtual Cell Autopsy (Mechanistic Inverse Electrochemistry).

Inverts routine terminal discharge curves V(q), I(t), T(t) into microscopic
internal cell degradation modes WITHOUT cell teardown and WITHOUT ever accessing
physical EIS measurements during fitting:

    V_model(q, t; theta) = U_p(y_0 + q / Q_p) - U_n(x_0 - q / Q_n)
                           - I * R_eff(T) * (1 - alpha_tr * exp(-t / tau_tr))
                           - I * tau_d * (q / Q_dis)^3

where:
    - Q_p(n)     -> LAM_pe(n) = 1 - Q_p(n) / Q_p(1)   (Cathode Active Material Loss)
    - Q_n(n)     -> LAM_ne(n) = 1 - Q_n(n) / Q_n(1)   (Anode Active Material Loss)
    - x_0(n), y_0(n) -> LLI(n) = 1 - Q_Li(n) / Q_Li(1),  Q_Li = y_0*Q_p + x_0*Q_n
    - R_eff(n)   -> Temperature-normalized (25 deg C) effective ohmic + charge-transfer
                    polarization resistance [Ohm]
    - tau_d(n)   -> Solid-state diffusion depletion polarization [Ohm]

Uncertainty quantification is performed analytically at every cycle via the
Gauss-Newton Laplace covariance approximation:
    Cov(theta) = sigma_V^2 * (J^T J + Lambda_prior)^(-1)
propagated to (LLI, LAM_ne, LAM_pe, R_eff) via the Jacobian delta method.

SCIENTIFIC INTEGRITY GUARANTEE:
    `VirtualCellAutopsy` and all discharge curve loaders NEVER import, read, or
    reference `nasa_eis.parquet` or any `.mat` impedance structs. Physical EIS
    validation lives strictly inside `BlindEISValidator` as a post-hoc evaluation.
"""

from __future__ import annotations

import logging
import pickle
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pybamm
import scipy.io as sio
from scipy.optimize import least_squares
from scipy.stats import pearsonr, spearmanr

from src.dctg.electrochem_core import (
    R_GAS_J_MOL_K,
    T_REF_K,
    extract_dqdv_features,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Half-Cell Open-Circuit Potential (OCP) Library
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChemistryOCP:
    """Tabulated positive & negative half-cell OCP curves for fast vectorized inversion."""

    name: str
    cathode_source: str
    anode_source: str
    s_pos: np.ndarray
    u_pos: np.ndarray
    s_neg: np.ndarray
    u_neg: np.ndarray
    u_pos_sorted: np.ndarray
    s_pos_for_sorted: np.ndarray
    is_flat_cathode: bool = False
    default_qp_factor: float = 1.90
    default_qn_factor: float = 1.35
    default_x0: float = 0.80
    alpha_tr: float = 0.35
    tau_tr_s: float = 180.0
    ea_r_j_mol: float = 16000.0


def _safari_lfp_cathode_ocp(y: np.ndarray) -> np.ndarray:
    """Safari & Delacourt (J. Electrochem. Soc. 2011) A123 LiFePO4 cathode OCP [V]."""
    yc = np.clip(y, 1e-4, 1.0 - 1e-4)
    return (
        3.4323
        - 0.8428 * np.exp(-80.2493 * (1.0 - yc) ** 1.3198)
        - 3.2474e-6 * np.exp(20.2645 * (1.0 - yc) ** 3.8003)
        + 3.2482e-6 * np.exp(20.2646 * (1.0 - yc) ** 3.7995)
    )


def _safari_graphite_anode_ocp(x: np.ndarray) -> np.ndarray:
    """Safari & Delacourt (J. Electrochem. Soc. 2011) graphite anode OCP [V]."""
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return (
        0.6379
        + 0.5416 * np.exp(-305.5309 * xc)
        + 0.044 * np.tanh(-(xc - 0.1958) / 0.1088)
        - 0.1978 * np.tanh((xc - 1.0571) / 0.0854)
        - 0.6875 * np.tanh((xc + 0.0117) / 0.0529)
        - 0.0175 * np.tanh((xc - 0.5692) / 0.0875)
    )


def _eval_pybamm_ocp(param_name: str, key: str, s_grid: np.ndarray) -> np.ndarray:
    """Evaluate a PyBaMM half-cell OCP expression or lookup table onto `s_grid`."""
    p = pybamm.ParameterValues(param_name)
    fn = p[key]
    if callable(fn):
        vals = [
            float(np.asarray(fn(pybamm.Scalar(float(s))).evaluate()).ravel()[0])
            for s in s_grid
        ]
        return np.asarray(vals, dtype=float)
    x_d = np.asarray(fn[1][0], dtype=float)
    y_d = np.asarray(fn[1][1], dtype=float)
    order = np.argsort(x_d)
    return np.interp(s_grid, x_d[order], y_d[order])


class HalfCellOCPLibrary:
    """Lazy-cached library of literature half-cell OCPs across battery chemistries."""

    _cache: Dict[str, ChemistryOCP] = {}

    @classmethod
    def get(cls, chemistry_key: str) -> ChemistryOCP:
        key = chemistry_key.upper().strip()
        if key in cls._cache:
            return cls._cache[key]

        s_std = np.linspace(0.002, 0.998, 1000)

        if key in ("NASA_LCO", "CALCE_LCO", "LCO"):
            u_pos = _eval_pybamm_ocp("Ecker2015", "Positive electrode OCP [V]", s_std)
            u_neg = _eval_pybamm_ocp("Ecker2015", "Negative electrode OCP [V]", s_std)
            ord_p = np.argsort(u_pos)
            ocp = ChemistryOCP(
                name=key,
                cathode_source="Ecker2015 (Layered Oxide)",
                anode_source="Ecker2015 (Graphite)",
                s_pos=s_std,
                u_pos=u_pos,
                s_neg=s_std,
                u_neg=u_neg,
                u_pos_sorted=u_pos[ord_p],
                s_pos_for_sorted=s_std[ord_p],
                is_flat_cathode=False,
                default_qp_factor=1.90,
                default_qn_factor=1.35,
                default_x0=0.80,
                alpha_tr=0.35 if key == "NASA_LCO" else 0.25,
                tau_tr_s=180.0 if key == "NASA_LCO" else 120.0,
            )
        elif key in ("SNL_NMC", "NMC"):
            u_pos = _eval_pybamm_ocp("Chen2020", "Positive electrode OCP [V]", s_std)
            u_neg = _eval_pybamm_ocp("Chen2020", "Negative electrode OCP [V]", s_std)
            ord_p = np.argsort(u_pos)
            ocp = ChemistryOCP(
                name=key,
                cathode_source="Chen2020 (NMC811)",
                anode_source="Chen2020 (Graphite-SiOx)",
                s_pos=s_std,
                u_pos=u_pos,
                s_neg=s_std,
                u_neg=u_neg,
                u_pos_sorted=u_pos[ord_p],
                s_pos_for_sorted=s_std[ord_p],
                is_flat_cathode=False,
                default_qp_factor=1.70,
                default_qn_factor=1.30,
                default_x0=0.85,
                alpha_tr=0.25,
                tau_tr_s=120.0,
            )
        elif key in ("SNL_NCA", "NCA"):
            # NCA_Kim2011 polynomial is physically calibrated on y in [0.18, 0.98]
            s_nca = np.linspace(0.18, 0.98, 1000)
            u_pos = _eval_pybamm_ocp("NCA_Kim2011", "Positive electrode OCP [V]", s_nca)
            u_neg = _eval_pybamm_ocp("NCA_Kim2011", "Negative electrode OCP [V]", s_std)
            ord_p = np.argsort(u_pos)
            ocp = ChemistryOCP(
                name=key,
                cathode_source="NCA_Kim2011 (NCA)",
                anode_source="NCA_Kim2011 (Graphite)",
                s_pos=s_nca,
                u_pos=u_pos,
                s_neg=s_std,
                u_neg=u_neg,
                u_pos_sorted=u_pos[ord_p],
                s_pos_for_sorted=s_nca[ord_p],
                is_flat_cathode=False,
                default_qp_factor=1.85,
                default_qn_factor=1.25,
                default_x0=0.85,
                alpha_tr=0.25,
                tau_tr_s=120.0,
            )
        elif key in ("SNL_LFP", "LFP"):
            u_pos = _safari_lfp_cathode_ocp(s_std)
            u_neg = _safari_graphite_anode_ocp(s_std)
            ord_p = np.argsort(u_pos)
            ocp = ChemistryOCP(
                name=key,
                cathode_source="Safari2011 (A123 LiFePO4)",
                anode_source="Safari2011 (Graphite)",
                s_pos=s_std,
                u_pos=u_pos,
                s_neg=s_std,
                u_neg=u_neg,
                u_pos_sorted=u_pos[ord_p],
                s_pos_for_sorted=s_std[ord_p],
                is_flat_cathode=True,
                default_qp_factor=1.15,
                default_qn_factor=1.20,
                default_x0=0.88,
                alpha_tr=0.25,
                tau_tr_s=120.0,
            )
        else:
            raise ValueError(f"Unsupported chemistry key: {chemistry_key}")

        cls._cache[key] = ocp
        return ocp


# ---------------------------------------------------------------------------
# 2. Discharge Curve Representation & Strict Voltage-Only Loaders
# ---------------------------------------------------------------------------

@dataclass
class DischargeCurve:
    """Single discharge half-cycle terminal telemetry (strictly zero EIS fields)."""

    cell_id: str
    cycle_number: int
    capacity_ah: np.ndarray
    voltage_v: np.ndarray
    current_a: np.ndarray  # Positive magnitude during discharge
    time_s: np.ndarray
    temperature_k: np.ndarray
    v_rest_v: float
    total_discharge_ah: float


def load_nasa_discharge_curves(mat_path: str | Path, cell_name: Optional[str] = None) -> List[DischargeCurve]:
    """
    Load ALL real discharge cycles from a NASA PCoE `.mat` file.

    Strictly extracts ONLY `type == 'discharge'` cycles (terminal V, I, T, t).
    Impedance entries inside the `.mat` file are completely ignored.
    """
    path = Path(mat_path)
    name = cell_name or path.stem
    mat = sio.loadmat(str(path), simplify_cells=True)
    cycles = mat[name]["cycle"]

    curves: List[DischargeCurve] = []
    dis_idx = 0
    for c in cycles:
        if c.get("type") != "discharge":
            continue
        dis_idx += 1
        d = c["data"]
        v = np.asarray(d["Voltage_measured"], dtype=float).ravel()
        i = np.asarray(d["Current_measured"], dtype=float).ravel()
        t = np.asarray(d["Time"], dtype=float).ravel()
        temp_c = np.asarray(d["Temperature_measured"], dtype=float).ravel()

        dt = np.diff(t, prepend=t[0])
        q = np.cumsum(-np.minimum(i, 0.0) * dt) / 3600.0
        load = i < -0.5
        if np.sum(load) < 10:
            continue
        idx_min = int(np.argmin(v[load]))
        load_idxs = np.where(load)[0][: idx_min + 1]

        qf = q[load_idxs]
        vf = v[load_idxs]
        ifl = np.abs(i[load_idxs])
        tf = t[load_idxs] - t[load_idxs[0]]
        Tf = temp_c[load_idxs] + 273.15
        v_rest = float(v[0])
        q_tot = float(d["Capacity"]) if np.isfinite(float(d.get("Capacity", np.nan))) else float(qf[-1])

        curves.append(
            DischargeCurve(
                cell_id=name,
                cycle_number=dis_idx,
                capacity_ah=qf,
                voltage_v=vf,
                current_a=ifl,
                time_s=tf,
                temperature_k=Tf,
                v_rest_v=v_rest,
                total_discharge_ah=q_tot,
            )
        )
    return curves


def load_batterylife_discharge_curves(
    pkl_path: str | Path,
    cell_label: Optional[str] = None,
    target_soh_stop: float = 0.72,
    max_cycles: int = 40,
    v_floor: float = 2.70,
    n_q_grid: int = 120,
    ambient_temp_c: float = 25.0,
) -> List[DischargeCurve]:
    """
    Load uniform-capacity-resampled diagnostic discharge curves from a BatteryLife `.pkl`.

    Uniform Q-resampling eliminates Arbin/MACCOR dV-triggered over-weighting of
    the empty vertical cliff below 2.7 V.
    """
    path = Path(pkl_path)
    with open(path, "rb") as f:
        obj = pickle.load(f)

    label = cell_label or str(obj.get("cell_id", path.stem))
    q_nom = float(obj.get("nominal_capacity_in_Ah", 1.0))
    cd = obj["cycle_data"]

    cands = []
    for c in cd:
        i = np.asarray(c["current_in_A"], dtype=float)
        v = np.asarray(c["voltage_in_V"], dtype=float)
        q = np.asarray(c["discharge_capacity_in_Ah"], dtype=float)
        t = np.asarray(c["time_in_s"], dtype=float)
        temp_raw = c.get("temperature_in_C")

        neg = i < -0.1
        if not np.any(neg):
            continue
        padded = np.concatenate([[False], neg, [False]])
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]
        best = int(np.argmax(ends - starts))
        s0, e0 = int(starts[best]), int(ends[best])
        if (e0 - s0) < 40:
            continue

        q_span = float(q[e0 - 1] - q[s0])
        i_med = float(np.median(np.abs(i[s0:e0])))
        if q_span > 0.35 * q_nom:
            cands.append((int(c["cycle_number"]), s0, e0, i, v, q, t, temp_raw, i_med, q_span))

    if not cands:
        raise ValueError(f"No valid dense discharge cycles found in {path}")

    # Select dominant diagnostic C-rate
    target_i = Counter([round(x[8], 1) for x in cands]).most_common(1)[0][0]
    sel = [x for x in cands if round(x[8], 1) == target_i]
    q0 = sel[0][9]

    filtered = [x for x in sel if (x[9] / q0) >= target_soh_stop]
    if len(filtered) < 5:
        filtered = sel
    if len(filtered) > max_cycles:
        pick = np.linspace(0, len(filtered) - 1, max_cycles).astype(int)
        filtered = [filtered[k] for k in pick]

    curves: List[DischargeCurve] = []
    for cyc_num, s0, e0, i, v, q, t, temp_raw, _, q_span in filtered:
        qs = q[s0:e0] - q[s0]
        vs = v[s0:e0]
        is_ = np.abs(i[s0:e0])
        ts = t[s0:e0] - t[s0]
        if temp_raw is not None and len(temp_raw) == len(v):
            temps = np.asarray(temp_raw[s0:e0], dtype=float)
            if not np.all(np.isfinite(temps)):
                temps = np.full_like(vs, ambient_temp_c)
        else:
            temps = np.full_like(vs, ambient_temp_c)

        valid = vs >= v_floor
        if int(np.sum(valid)) < 20:
            valid = np.ones_like(vs, dtype=bool)
        qs, vs, is_, ts, temps = qs[valid], vs[valid], is_[valid], ts[valid], temps[valid]

        q_u, u_idx = np.unique(qs, return_index=True)
        if q_u.size < 15:
            continue
        q_grid = np.linspace(q_u[0], q_u[-1], n_q_grid)
        v_grid = np.interp(q_grid, q_u, vs[u_idx])
        i_grid = np.interp(q_grid, q_u, is_[u_idx])
        t_grid = np.interp(q_grid, q_u, ts[u_idx])
        T_grid = np.interp(q_grid, q_u, temps[u_idx]) + 273.15

        if s0 > 0 and abs(float(i[s0 - 1])) < 0.05:
            v_rest = float(v[s0 - 1])
        else:
            v_rest = float(v_grid[0] + i_grid[0] * 0.06)

        curves.append(
            DischargeCurve(
                cell_id=label,
                cycle_number=cyc_num,
                capacity_ah=q_grid,
                voltage_v=v_grid,
                current_a=i_grid,
                time_s=t_grid,
                temperature_k=T_grid,
                v_rest_v=v_rest,
                total_discharge_ah=q_span,
            )
        )
    return curves


# ---------------------------------------------------------------------------
# 3. Mechanistic Dual-Electrode Virtual Cell Autopsy Inverter
# ---------------------------------------------------------------------------

@dataclass
class CycleAutopsyRecord:
    """Mechanistic health & Laplace uncertainty estimates for a single cycle."""

    cell_id: str
    cycle: int
    capacity_ah: float
    soh_pct: float
    # Inverted 5 microscopic parameters
    qp_ah: float
    qn_ah: float
    x0: float
    y0: float
    q_li_ah: float
    reff_ohm: float
    taud_ohm: float
    # Derived degradation modes [%]
    lli_pct: float
    lam_ne_pct: float
    lam_pe_pct: float
    # Bayesian Gauss-Newton Laplace 1-sigma standard errors
    lli_se_pct: float
    lam_ne_se_pct: float
    lam_pe_se_pct: float
    reff_se_ohm: float
    taud_se_ohm: float
    # Voltage reconstruction accuracy
    voltage_rmse_mv: float
    voltage_mae_mv: float
    voltage_max_err_mv: float
    voltage_r2: float


@dataclass
class CellAutopsySummary:
    """Full-lifetime virtual autopsy output for one cell."""

    cell_id: str
    chemistry: str
    cathode_ocp: str
    anode_ocp: str
    n_cycles: int
    fresh_blueprint: Dict[str, float]
    voltage_rmse_median_mv: float
    voltage_rmse_mean_mv: float
    voltage_rmse_p95_mv: float
    records: List[CycleAutopsyRecord]
    sample_reconstructions: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.records])


class VirtualCellAutopsy:
    """
    Mechanistic Dual-Electrode Stoichiometry + Kinetic Polarization Inverter.

    Uses bounded MAP Gauss-Newton nonlinear least squares (`scipy.optimize.least_squares`)
    with exact Laplace covariance propagation. Strictly voltage-only: never sees EIS.
    """

    def __init__(
        self,
        chemistry_key: str,
        enable_temperature_arrhenius: bool = True,
        structural_step_sigma_ah: float = 0.05,
        stoich_step_sigma: float = 0.03,
        sigma_v_prior_v: float = 0.012,
    ) -> None:
        self.ocp = HalfCellOCPLibrary.get(chemistry_key)
        self.enable_temperature_arrhenius = enable_temperature_arrhenius
        self.structural_step_sigma_ah = structural_step_sigma_ah
        self.stoich_step_sigma = stoich_step_sigma
        self.sigma_v_prior_v = sigma_v_prior_v

    def _compute_y0(self, x0: float, v_rest: float) -> float:
        if self.ocp.is_flat_cathode:
            # LFP flat two-phase cathode starts fully delithiated at top-of-charge
            return 0.02
        pmin = float(self.ocp.s_pos[0]) + 0.005
        pmax = float(self.ocp.s_pos[-1]) - 0.15
        un0 = float(np.interp(x0, self.ocp.s_neg, self.ocp.u_neg))
        y0 = float(np.interp(v_rest + un0, self.ocp.u_pos_sorted, self.ocp.s_pos_for_sorted))
        return float(np.clip(y0, pmin, pmax))

    def predict_voltage(
        self,
        theta: np.ndarray,
        curve: DischargeCurve,
    ) -> Tuple[np.ndarray, float]:
        """Forward mechanistic electrochemical voltage model V_model(q, t; theta)."""
        qp, qn, x0, reff, taud = (
            float(theta[0]),
            float(theta[1]),
            float(theta[2]),
            float(theta[3]),
            float(theta[4]),
        )
        y0 = self._compute_y0(x0, curve.v_rest_v)

        pmin = float(self.ocp.s_pos[0]) + 0.002
        pmax = float(self.ocp.s_pos[-1]) - 0.002
        y = np.clip(y0 + curve.capacity_ah / qp, pmin, pmax)
        x = np.clip(x0 - curve.capacity_ah / qn, 0.003, 0.997)

        ocv = np.interp(y, self.ocp.s_pos, self.ocp.u_pos) - np.interp(
            x, self.ocp.s_neg, self.ocp.u_neg
        )

        if self.enable_temperature_arrhenius:
            ea_r = self.ocp.ea_r_j_mol / R_GAS_J_MOL_K
            arrh = np.exp(ea_r * (1.0 / curve.temperature_k - 1.0 / T_REF_K))
        else:
            arrh = 1.0

        trans = 1.0 - self.ocp.alpha_tr * np.exp(-curve.time_s / self.ocp.tau_tr_s)
        q_scale = max(float(curve.capacity_ah[-1]), 1e-3)
        dod = np.clip(curve.capacity_ah / q_scale, 0.0, 1.0)
        phi_diff = dod**3

        v_pred = ocv - curve.current_a * reff * arrh * trans - curve.current_a * taud * phi_diff
        return v_pred, y0

    def _laplace_uncertainty(
        self,
        theta: np.ndarray,
        jac: np.ndarray,
        r_data: np.ndarray,
        v_rest: float,
        qp0: float,
        qn0: float,
        qli0: float,
    ) -> Tuple[float, float, float, float, float]:
        """
        Compute Gauss-Newton Laplace posterior standard errors for
        (LLI %, LAM_ne %, LAM_pe %, R_eff [Ohm], tau_d [Ohm]).
        """
        dof = max(1, r_data.size - 5)
        sigma2 = float(np.sum(r_data**2) / dof)
        H = jac.T @ jac + 1e-8 * np.eye(5)
        try:
            cov = sigma2 * np.linalg.inv(H)
        except np.linalg.LinAlgError:
            cov = sigma2 * np.linalg.pinv(H)

        # Delta-method Jacobian for LLI, LAM_ne, LAM_pe w.r.t. theta = [Qp, Qn, x0, Reff, taud]
        eps = 1e-4
        qp, qn, x0 = float(theta[0]), float(theta[1]), float(theta[2])
        y0 = self._compute_y0(x0, v_rest)
        y0_p = self._compute_y0(min(0.99, x0 + eps), v_rest)
        y0_m = self._compute_y0(max(0.05, x0 - eps), v_rest)
        dy0_dx0 = (y0_p - y0_m) / (min(0.99, x0 + eps) - max(0.05, x0 - eps))

        # LLI_pct = 100 * (1 - (y0*Qp + x0*Qn) / Qli0)
        g_lli = np.array([
            -100.0 * y0 / qli0,
            -100.0 * x0 / qli0,
            -100.0 * (dy0_dx0 * qp + qn) / qli0,
            0.0,
            0.0,
        ])
        g_lam_ne = np.array([0.0, -100.0 / qn0, 0.0, 0.0, 0.0])
        g_lam_pe = np.array([-100.0 / qp0, 0.0, 0.0, 0.0, 0.0])

        lli_se = float(np.sqrt(max(0.0, float(g_lli @ cov @ g_lli))))
        lam_ne_se = float(np.sqrt(max(0.0, float(g_lam_ne @ cov @ g_lam_ne))))
        lam_pe_se = float(np.sqrt(max(0.0, float(g_lam_pe @ cov @ g_lam_pe))))
        reff_se = float(np.sqrt(max(0.0, float(cov[3, 3]))))
        taud_se = float(np.sqrt(max(0.0, float(cov[4, 4]))))
        return lli_se, lam_ne_se, lam_pe_se, reff_se, taud_se

    def run_cell_autopsy(
        self,
        curves: Sequence[DischargeCurve],
        save_reconstruction_indices: Optional[Sequence[int]] = None,
    ) -> CellAutopsySummary:
        """
        Execute sequential MAP Gauss-Newton virtual cell autopsy across all cycles.
        """
        if not curves:
            raise ValueError("Empty discharge curve list passed to run_cell_autopsy.")

        c0 = curves[0]
        qmax0 = max(float(c0.capacity_ah[-1]), 1e-3)
        qtot0 = max(float(c0.total_discharge_ah), 1e-3)

        # --- Step 1: Fresh-cell blueprint identification on Cycle 1 ---
        qp_init = self.ocp.default_qp_factor * qmax0
        qn_init = self.ocp.default_qn_factor * qmax0
        x0_init = self.ocp.default_x0

        def res_blueprint(theta: np.ndarray) -> np.ndarray:
            v_pred, _ = self.predict_voltage(theta, c0)
            r_data = v_pred - c0.voltage_v
            # Light physical N/P balance prior on cycle 1 to break fresh-cell gauge ambiguity
            r_prior = np.array([
                (theta[2] - x0_init) / 0.12,
                (theta[0] / qmax0 - self.ocp.default_qp_factor) / 0.35,
            ]) * 0.015
            return np.concatenate([r_data, r_prior])

        lb0 = [0.95 * qmax0, 0.95 * qmax0, 0.65, 0.005, 0.0]
        ub0 = [2.60 * qmax0, 2.20 * qmax0, 0.96, 0.35, 0.30]
        x_start0 = np.clip([qp_init, qn_init, x0_init, 0.12, 0.04], lb0, ub0)
        sol0 = least_squares(res_blueprint, x_start0, bounds=(lb0, ub0), max_nfev=800)

        qp0, qn0, x0_0, reff0, taud0 = [float(v) for v in sol0.x]
        _, y0_0 = self.predict_voltage(sol0.x, c0)
        qli0 = y0_0 * qp0 + x0_0 * qn0

        fresh_blueprint = {
            "qp0_ah": qp0,
            "qn0_ah": qn0,
            "x0_0": x0_0,
            "y0_0": y0_0,
            "q_li0_ah": qli0,
            "reff0_ohm": reff0,
            "taud0_ohm": taud0,
            "q_dis0_ah": qtot0,
        }

        # --- Step 2: Cycle-by-cycle MAP Gauss-Newton inversion ---
        records: List[CycleAutopsyRecord] = []
        reconstructions: Dict[str, Dict[str, Any]] = {}
        if save_reconstruction_indices is None:
            save_set = {0, len(curves) // 2, len(curves) - 1}
        else:
            save_set = {idx if idx >= 0 else len(curves) + idx for idx in save_reconstruction_indices}

        prev = sol0.x.copy()
        w_q = self.sigma_v_prior_v / max(self.structural_step_sigma_ah * (qmax0 / 1.85), 1e-3)
        w_x = self.sigma_v_prior_v / max(self.stoich_step_sigma, 1e-3)

        for idx, curve in enumerate(curves):
            # Irreversibility thermodynamic bounds on Qp, Qn; Reff completely unpenalized!
            lb = [0.40 * qp0, 0.40 * qn0, 0.25, 0.005, 0.0]
            ub = [1.01 * qp0, 1.01 * qn0, 0.96, 0.50, 0.45]
            prev_ref = prev.copy()

            def res_cycle(theta: np.ndarray) -> np.ndarray:
                v_pred, _ = self.predict_voltage(theta, curve)
                r_data = v_pred - curve.voltage_v
                # Smoothness prior ONLY on structural electrode states (Qp, Qn, x0).
                # R_eff and tau_d carry ZERO regularization so impedance estimates stay unbiased!
                r_prior = np.array([
                    (theta[0] - prev_ref[0]) * w_q,
                    (theta[1] - prev_ref[1]) * w_q,
                    (theta[2] - prev_ref[2]) * w_x,
                ])
                return np.concatenate([r_data, r_prior])

            sol = least_squares(res_cycle, np.clip(prev, lb, ub), bounds=(lb, ub), max_nfev=600)
            prev = sol.x.copy()

            v_pred, y0 = self.predict_voltage(sol.x, curve)
            r_v = v_pred - curve.voltage_v
            rmse_mv = float(np.sqrt(np.mean(r_v**2)) * 1000.0)
            mae_mv = float(np.mean(np.abs(r_v)) * 1000.0)
            max_err_mv = float(np.max(np.abs(r_v)) * 1000.0)
            ss_tot = float(np.sum((curve.voltage_v - np.mean(curve.voltage_v)) ** 2))
            r2_v = float(1.0 - np.sum(r_v**2) / max(ss_tot, 1e-12))

            qp, qn, x0, reff, taud = [float(v) for v in sol.x]
            qli = y0 * qp + x0 * qn
            lli_pct = (1.0 - qli / qli0) * 100.0
            lam_ne_pct = (1.0 - qn / qn0) * 100.0
            lam_pe_pct = (1.0 - qp / qp0) * 100.0
            soh_pct = (curve.total_discharge_ah / qtot0) * 100.0

            lli_se, lam_ne_se, lam_pe_se, reff_se, taud_se = self._laplace_uncertainty(
                sol.x, sol.jac, r_v, curve.v_rest_v, qp0, qn0, qli0
            )

            records.append(
                CycleAutopsyRecord(
                    cell_id=curve.cell_id,
                    cycle=curve.cycle_number,
                    capacity_ah=curve.total_discharge_ah,
                    soh_pct=soh_pct,
                    qp_ah=qp,
                    qn_ah=qn,
                    x0=x0,
                    y0=y0,
                    q_li_ah=qli,
                    reff_ohm=reff,
                    taud_ohm=taud,
                    lli_pct=lli_pct,
                    lam_ne_pct=lam_ne_pct,
                    lam_pe_pct=lam_pe_pct,
                    lli_se_pct=lli_se,
                    lam_ne_se_pct=lam_ne_se,
                    lam_pe_se_pct=lam_pe_se,
                    reff_se_ohm=reff_se,
                    taud_se_ohm=taud_se,
                    voltage_rmse_mv=rmse_mv,
                    voltage_mae_mv=mae_mv,
                    voltage_max_err_mv=max_err_mv,
                    voltage_r2=r2_v,
                )
            )

            if idx in save_set:
                dqdv_meas = extract_dqdv_features(curve.voltage_v, curve.capacity_ah)
                dqdv_model = extract_dqdv_features(v_pred, curve.capacity_ah)
                reconstructions[f"cycle_{curve.cycle_number}"] = {
                    "cycle": curve.cycle_number,
                    "rmse_mv": rmse_mv,
                    "mae_mv": mae_mv,
                    "q_ah": curve.capacity_ah.tolist(),
                    "v_meas": curve.voltage_v.tolist(),
                    "v_model": v_pred.tolist(),
                    "dqdv_meas_v": dqdv_meas["v_grid"].tolist(),
                    "dqdv_meas": dqdv_meas["dqdv_curve"].tolist(),
                    "dqdv_model_v": dqdv_model["v_grid"].tolist(),
                    "dqdv_model": dqdv_model["dqdv_curve"].tolist(),
                }

        rmses = np.array([r.voltage_rmse_mv for r in records], dtype=float)
        return CellAutopsySummary(
            cell_id=c0.cell_id,
            chemistry=self.ocp.name,
            cathode_ocp=self.ocp.cathode_source,
            anode_ocp=self.ocp.anode_source,
            n_cycles=len(records),
            fresh_blueprint=fresh_blueprint,
            voltage_rmse_median_mv=float(np.median(rmses)),
            voltage_rmse_mean_mv=float(np.mean(rmses)),
            voltage_rmse_p95_mv=float(np.percentile(rmses, 95)),
            records=records,
            sample_reconstructions=reconstructions,
        )


# ---------------------------------------------------------------------------
# 4. Strictly Post-Hoc Blind EIS Validator
# ---------------------------------------------------------------------------

class BlindEISValidator:
    """
    Post-hoc blind validation of voltage-only inverted R_eff(n) against
    held-out physical NASA EIS spectroscopy (`data/consolidated/nasa_eis.parquet`).
    """

    @staticmethod
    def validate(
        autopsy_df: pd.DataFrame,
        eis_parquet_path: str | Path,
        cells: Sequence[str] = ("B0005", "B0006", "B0007", "B0018"),
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        eis = pd.read_parquet(eis_parquet_path)
        eis_sub = eis[eis["raw_cell_id"].isin(list(cells))].copy()

        # Average multiple EIS sweeps attached to the same nearest discharge cycle
        eis_agg = (
            eis_sub.groupby(["raw_cell_id", "nearest_discharge_cycle"], as_index=False)[
                ["re_ohm", "rct_ohm", "r_total_ohm"]
            ]
            .mean()
            .rename(columns={"raw_cell_id": "cell_id", "nearest_discharge_cycle": "cycle"})
        )

        merged = autopsy_df.merge(eis_agg, on=["cell_id", "cycle"], how="inner").sort_values(
            ["cell_id", "cycle"]
        )
        if merged.empty:
            raise ValueError("No matched cycle-EIS rows found during blind validation.")

        # Pooled metrics against physical Re + Rct, Re, Rct
        r_tot, p_tot = pearsonr(merged["reff_ohm"], merged["r_total_ohm"])
        rho_tot, sp_tot = spearmanr(merged["reff_ohm"], merged["r_total_ohm"])
        r_re, _ = pearsonr(merged["reff_ohm"], merged["re_ohm"])
        r_rct, _ = pearsonr(merged["reff_ohm"], merged["rct_ohm"])
        slope_all, intercept_all = np.polyfit(merged["reff_ohm"], merged["r_total_ohm"], 1)

        # Per-cell blind correlations
        per_cell: Dict[str, Dict[str, Any]] = {}
        for cid, g in merged.groupby("cell_id"):
            rc, pc = pearsonr(g["reff_ohm"], g["r_total_ohm"])
            rhoc, spc = spearmanr(g["reff_ohm"], g["r_total_ohm"])
            per_cell[str(cid)] = {
                "n_matched_cycles": int(len(g)),
                "pearson_r": float(rc),
                "pearson_p": float(pc),
                "spearman_rho": float(rhoc),
                "spearman_p": float(spc),
                "r2_linear": float(rc**2),
                "reff_min_mohm": float(g["reff_ohm"].min() * 1000.0),
                "reff_max_mohm": float(g["reff_ohm"].max() * 1000.0),
                "eis_rtotal_min_mohm": float(g["r_total_ohm"].min() * 1000.0),
                "eis_rtotal_max_mohm": float(g["r_total_ohm"].max() * 1000.0),
            }

        # Strict Leave-One-Cell-Out (LOCO) Blind EIS Prediction
        # Train linear ohmic-to-EIS bridge on 3 NASA cells, evaluate blindly on the 4th!
        loco_folds: Dict[str, Dict[str, float]] = {}
        loco_true_all: List[float] = []
        loco_pred_all: List[float] = []
        merged["loco_pred_eis_ohm"] = np.nan

        for held in cells:
            tr = merged[merged["cell_id"] != held]
            te = merged[merged["cell_id"] == held]
            if te.empty:
                continue
            slope, intercept = np.polyfit(tr["reff_ohm"], tr["r_total_ohm"], 1)
            pred = slope * te["reff_ohm"].to_numpy() + intercept
            true = te["r_total_ohm"].to_numpy()
            merged.loc[merged["cell_id"] == held, "loco_pred_eis_ohm"] = pred

            mae_mohm = float(np.mean(np.abs(pred - true)) * 1000.0)
            rmse_mohm = float(np.sqrt(np.mean((pred - true) ** 2)) * 1000.0)
            mape_pct = float(np.mean(np.abs(pred - true) / np.maximum(true, 1e-6)) * 100.0)
            r_fold, _ = pearsonr(pred, true)
            loco_folds[str(held)] = {
                "n_eval": int(len(te)),
                "bridge_slope": float(slope),
                "bridge_intercept_mohm": float(intercept * 1000.0),
                "mae_mohm": mae_mohm,
                "rmse_mohm": rmse_mohm,
                "mape_pct": mape_pct,
                "pearson_r": float(r_fold),
            }
            loco_true_all.extend(true.tolist())
            loco_pred_all.extend(pred.tolist())

        lt = np.asarray(loco_true_all, dtype=float)
        lp = np.asarray(loco_pred_all, dtype=float)
        loco_overall_mae = float(np.mean(np.abs(lp - lt)) * 1000.0)
        loco_overall_rmse = float(np.sqrt(np.mean((lp - lt) ** 2)) * 1000.0)
        loco_overall_mape = float(np.mean(np.abs(lp - lt) / np.maximum(lt, 1e-6)) * 100.0)
        loco_overall_r2 = float(1.0 - np.sum((lp - lt) ** 2) / np.sum((lt - np.mean(lt)) ** 2))

        # Secondary diagnostic: BOL-anchored Delta-EIS LOCO (removes cell-holder contact offset)
        merged["delta_reff_ohm"] = merged.groupby("cell_id")["reff_ohm"].transform(lambda s: s - s.iloc[0])
        merged["delta_eis_ohm"] = merged.groupby("cell_id")["r_total_ohm"].transform(lambda s: s - s.iloc[0])
        d_true_all, d_pred_all = [], []
        delta_loco_folds: Dict[str, Dict[str, float]] = {}
        for held in cells:
            tr = merged[merged["cell_id"] != held]
            te = merged[merged["cell_id"] == held]
            if te.empty:
                continue
            # Zero-intercept physical slope: dR_EIS = alpha * dR_eff
            x_tr = tr["delta_reff_ohm"].to_numpy()
            y_tr = tr["delta_eis_ohm"].to_numpy()
            alpha = float(np.dot(x_tr, y_tr) / max(float(np.dot(x_tr, x_tr)), 1e-12))
            pred_d = alpha * te["delta_reff_ohm"].to_numpy()
            true_d = te["delta_eis_ohm"].to_numpy()
            delta_loco_folds[str(held)] = {
                "alpha": alpha,
                "delta_mae_mohm": float(np.mean(np.abs(pred_d - true_d)) * 1000.0),
                "delta_rmse_mohm": float(np.sqrt(np.mean((pred_d - true_d) ** 2)) * 1000.0),
            }
            d_true_all.extend(true_d.tolist())
            d_pred_all.extend(pred_d.tolist())
        dt_arr = np.asarray(d_true_all, dtype=float)
        dp_arr = np.asarray(d_pred_all, dtype=float)
        delta_loco_mae = float(np.mean(np.abs(dp_arr - dt_arr)) * 1000.0)
        delta_loco_r2 = float(1.0 - np.sum((dp_arr - dt_arr) ** 2) / np.sum((dt_arr - np.mean(dt_arr)) ** 2))

        report = {
            "n_matched_cycle_eis_pairs": int(len(merged)),
            "cells_evaluated": list(cells),
            "pooled_metrics": {
                "pearson_r": float(r_tot),
                "pearson_p": float(p_tot),
                "spearman_rho": float(rho_tot),
                "spearman_p": float(sp_tot),
                "r2_linear": float(r_tot**2),
                "pearson_r_vs_re": float(r_re),
                "pearson_r_vs_rct": float(r_rct),
                "pooled_bridge_slope": float(slope_all),
                "pooled_bridge_intercept_mohm": float(intercept_all * 1000.0),
            },
            "per_cell_metrics": per_cell,
            "leave_one_cell_out_eis_prediction": {
                "overall_mae_mohm": loco_overall_mae,
                "overall_rmse_mohm": loco_overall_rmse,
                "overall_mape_pct": loco_overall_mape,
                "overall_r2": loco_overall_r2,
                "folds": loco_folds,
            },
            "bol_anchored_delta_eis_loco": {
                "overall_delta_mae_mohm": delta_loco_mae,
                "overall_delta_r2": delta_loco_r2,
                "folds": delta_loco_folds,
            },
        }
        return report, merged


# ---------------------------------------------------------------------------
# 5. Cross-Chemistry Mechanistic Fingerprint Summarizer
# ---------------------------------------------------------------------------

def compute_mechanistic_fingerprint(summary: CellAutopsySummary) -> Dict[str, Any]:
    """
    Summarize end-of-horizon mechanistic degradation modes and normalized shares
    (LLI, LAM_ne, LAM_pe, Kinetic Resistance Growth) for cross-chemistry comparison.
    """
    first = summary.records[0]
    last = summary.records[-1]

    lli = max(0.0, float(last.lli_pct))
    lam_ne = max(0.0, float(last.lam_ne_pct))
    lam_pe = max(0.0, float(last.lam_pe_pct))
    delta_r_pct = max(0.0, (float(last.reff_ohm) / max(float(first.reff_ohm), 1e-6) - 1.0) * 100.0)

    denom = max(lli + lam_ne + lam_pe + delta_r_pct, 1e-6)
    shares = {
        "lli_share_pct": float(100.0 * lli / denom),
        "lam_ne_share_pct": float(100.0 * lam_ne / denom),
        "lam_pe_share_pct": float(100.0 * lam_pe / denom),
        "resistance_share_pct": float(100.0 * delta_r_pct / denom),
    }

    dominant_mode = max(
        [
            ("LLI (SEI / Li Loss)", shares["lli_share_pct"]),
            ("LAM_ne (Anode Loss)", shares["lam_ne_share_pct"]),
            ("LAM_pe (Cathode Loss)", shares["lam_pe_share_pct"]),
            ("Kinetic Resistance Growth", shares["resistance_share_pct"]),
        ],
        key=lambda kv: kv[1],
    )[0]

    return {
        "cell_id": summary.cell_id,
        "chemistry": summary.chemistry,
        "cathode_ocp": summary.cathode_ocp,
        "anode_ocp": summary.anode_ocp,
        "n_diagnostic_cycles": summary.n_cycles,
        "cycle_start": int(first.cycle),
        "cycle_end": int(last.cycle),
        "soh_final_pct": float(last.soh_pct),
        "capacity_fade_pct": float(100.0 - last.soh_pct),
        "voltage_rmse_median_mv": summary.voltage_rmse_median_mv,
        "voltage_rmse_mean_mv": summary.voltage_rmse_mean_mv,
        "raw_modes": {
            "lli_pct": float(last.lli_pct),
            "lli_se_pct": float(last.lli_se_pct),
            "lam_ne_pct": float(last.lam_ne_pct),
            "lam_ne_se_pct": float(last.lam_ne_se_pct),
            "lam_pe_pct": float(last.lam_pe_pct),
            "lam_pe_se_pct": float(last.lam_pe_se_pct),
            "reff_bol_mohm": float(first.reff_ohm * 1000.0),
            "reff_eol_mohm": float(last.reff_ohm * 1000.0),
            "delta_reff_pct": delta_r_pct,
        },
        "normalized_shares": shares,
        "dominant_mode": dominant_mode,
    }
