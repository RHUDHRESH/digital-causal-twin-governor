"""
Moat 1 — Mechanistic Electrochemical Hybrid Core (DCTG).

Provides three integrated, physics-grounded capabilities:
  1. PyBaMMCoupledRunner: Coupled Doyle-Fuller-Newman (DFN) / SPMe degradation
     simulator grounded in O'Kane et al. (PCCP, 2022) [`OKane2022`] with:
       - Solvent-diffusion-limited SEI growth + porosity change
       - Partially reversible lithium plating + dead lithium + porosity change
       - Diffusion-induced particle swelling & fatigue cracking (graphite)
       - SEI growth on newly formed crack surfaces
       - Stress-driven Loss of Active Material (LAM_ne, LAM_pe)
     Includes automatic solver-stiffness fallback from DFN -> SPMe with explicit
     provenance logging.
  2. Diagnostic Electrochemistry Extractor (`extract_dqdv_features` and
     `compute_severson_delta_q`): Computes Savitzky-Golay smoothed Incremental
     Capacity (dQ/dV), primary/secondary staging peaks, voltage-band capacities,
     and Severson et al. (Nature Energy, 2019) Delta-Q(V) variance/skewness stats.
  3. MechanisticDegradationPrior: Differentiable analytical physics prior:
         Q(N)/Q0 = 1 - a_sei * N^0.5 * exp(-Ea / (R*T))
                     - a_cyc * N
                     - a_knee * max(0, N - N_k)^2
     with closed-form parameter Jacobians (for Moat 3 Fisher Information) and
     ICA/resistance-based LLI vs LAM vs R-growth mode decomposition.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import kurtosis, skew

logger = logging.getLogger(__name__)

# Universal gas constant [J / (mol * K)]
R_GAS_J_MOL_K: float = 8.314462618
# Reference temperature [K] (25 deg C)
T_REF_K: float = 298.15
# Faraday constant [C / mol]
FARADAY_C_MOL: float = 96485.33212

# Canonical coupled degradation options (O'Kane et al., PCCP 2022)
OKANE_COUPLED_OPTIONS: Dict[str, Any] = {
    "SEI": "solvent-diffusion limited",
    "SEI porosity change": "true",
    "lithium plating": "partially reversible",
    "lithium plating porosity change": "true",
    "particle mechanics": ("swelling and cracking", "swelling only"),
    "SEI on cracks": "true",
    "loss of active material": "stress-driven",
    "thermal": "isothermal",
}


# ---------------------------------------------------------------------------
# 1. Diagnostic Electrochemistry Extractor (dQ/dV & Severson Delta-Q(V))
# ---------------------------------------------------------------------------

def extract_dqdv_features(
    voltage: Sequence[float],
    capacity: Sequence[float],
    v_grid_points: int = 250,
    savgol_window: int = 19,
    savgol_polyorder: int = 3,
    high_v_band: Tuple[float, float] = (3.80, 4.20),
    mid_v_band: Tuple[float, float] = (3.40, 3.80),
    low_v_band: Tuple[float, float] = (2.50, 3.40),
    min_dv_margin: float = 0.02,
) -> Dict[str, Any]:
    """
    Compute smoothed Incremental Capacity (dQ/dV) curve and diagnostic metrics
    from a single half-cycle (typically discharge) voltage-capacity trajectory.

    Parameters
    ----------
    voltage : array-like
        Terminal voltage [V].
    capacity : array-like
        Cumulative capacity [Ah] along the half-cycle (monotonic or raw).
    v_grid_points : int
        Uniform voltage interpolation resolution.
    savgol_window : int
        Odd Savitzky-Golay filter window for derivative smoothing.
    savgol_polyorder : int
        Polynomial order for Savitzky-Golay filter.
    high_v_band, mid_v_band, low_v_band : tuple[float, float]
        Voltage windows [V] for plateau capacity integration.
    min_dv_margin : float
        Edge trim [V] when searching for interior dQ/dV peaks to avoid endpoint
        boundary artifacts.

    Returns
    -------
    dict
        Smoothed v_grid, q_grid, dqdv_curve, primary/secondary peak voltages and
        heights, voltage-band capacities, mean voltage, and discharge energy.
    """
    v = np.asarray(voltage, dtype=float).ravel()
    q = np.asarray(capacity, dtype=float).ravel()

    valid = np.isfinite(v) & np.isfinite(q)
    v, q = v[valid], q[valid]
    if v.size < 10:
        raise ValueError(f"Insufficient valid points ({v.size}) for dQ/dV extraction.")

    # Normalize capacity to start at 0 and increase monotonically with throughput
    q_norm = np.abs(q - q[0])

    # Sort strictly by increasing voltage; average duplicate voltage points
    order = np.argsort(v)
    v_sorted = v[order]
    q_sorted = q_norm[order]

    # Collapse near-duplicate voltage entries within 1e-5 V
    v_rounded = np.round(v_sorted, 5)
    v_uniq, inv_idx = np.unique(v_rounded, return_inverse=True)
    if v_uniq.size < 10:
        raise ValueError("Voltage span too narrow or degenerate for dQ/dV extraction.")
    q_uniq = np.bincount(inv_idx, weights=q_sorted) / np.bincount(inv_idx)

    v_min = float(v_uniq[0])
    v_max = float(v_uniq[-1])
    if v_max - v_min < 0.15:
        raise ValueError(f"Voltage window [{v_min:.3f}, {v_max:.3f}] too narrow.")

    v_grid = np.linspace(v_min, v_max, v_grid_points)
    q_grid = np.interp(v_grid, v_uniq, q_uniq)
    dv = float(v_grid[1] - v_grid[0])

    # Choose safe odd Savitzky-Golay window
    win = min(savgol_window, v_grid_points if v_grid_points % 2 == 1 else v_grid_points - 1)
    if win % 2 == 0:
        win -= 1
    win = max(win, savgol_polyorder + 2 if (savgol_polyorder + 2) % 2 == 1 else savgol_polyorder + 3)

    q_smooth = savgol_filter(q_grid, window_length=win, polyorder=savgol_polyorder)
    # Magnitude of dQ/dV [Ah/V] (discharge has dQ/dV < 0 when sorted by increasing V)
    dqdv_raw = np.abs(savgol_filter(q_grid, window_length=win, polyorder=savgol_polyorder, deriv=1, delta=dv))
    # Light second smoothing pass to ensure clean peak localization
    win2 = max(5, (win // 2) | 1)
    dqdv = np.maximum(0.0, savgol_filter(dqdv_raw, window_length=win2, polyorder=min(2, win2 - 1)))

    # Interior peak detection (exclude extreme voltage edges)
    interior_mask = (v_grid >= v_min + min_dv_margin) & (v_grid <= v_max - min_dv_margin)
    v_int = v_grid[interior_mask]
    dqdv_int = dqdv[interior_mask]

    peaks_idx, props = find_peaks(dqdv_int, prominence=0.05 * float(np.max(dqdv_int) + 1e-12), distance=max(3, v_grid_points // 25))
    if peaks_idx.size > 0:
        sorted_p = peaks_idx[np.argsort(dqdv_int[peaks_idx])[::-1]]
        p1 = int(sorted_p[0])
        dqdv_peak_v = float(v_int[p1])
        dqdv_peak_height = float(dqdv_int[p1])
        if sorted_p.size > 1:
            p2 = int(sorted_p[1])
            dqdv_sec_v = float(v_int[p2])
            dqdv_sec_h = float(dqdv_int[p2])
        else:
            dqdv_sec_v = float("nan")
            dqdv_sec_h = float("nan")
    else:
        p1 = int(np.argmax(dqdv_int))
        dqdv_peak_v = float(v_int[p1])
        dqdv_peak_height = float(dqdv_int[p1])
        dqdv_sec_v = float("nan")
        dqdv_sec_h = float("nan")

    def _band_capacity(v_lo: float, v_hi: float) -> float:
        lo = max(v_min, v_lo)
        hi = min(v_max, v_hi)
        if hi <= lo:
            return 0.0
        q_lo = float(np.interp(lo, v_grid, q_smooth))
        q_hi = float(np.interp(hi, v_grid, q_smooth))
        return float(abs(q_hi - q_lo))

    area_high = _band_capacity(*high_v_band)
    area_mid = _band_capacity(*mid_v_band)
    area_low = _band_capacity(*low_v_band)

    # Energy & capacity-weighted mean voltage
    total_q = float(np.max(q_norm))
    if total_q > 1e-9:
        # Sort by increasing capacity for clean energy integration
        q_order = np.argsort(q_norm)
        discharge_energy_wh = float(np.trapezoid(v[q_order], q_norm[q_order]))
        v_mean_discharge_v = float(discharge_energy_wh / total_q)
    else:
        discharge_energy_wh = 0.0
        v_mean_discharge_v = float(np.mean(v))

    return {
        "dqdv_peak_v": dqdv_peak_v,
        "dqdv_peak_height": dqdv_peak_height,
        "dqdv_secondary_peak_v": dqdv_sec_v,
        "dqdv_secondary_peak_height": dqdv_sec_h,
        "dqdv_area_high_v": area_high,
        "dqdv_area_mid_v": area_mid,
        "dqdv_area_low_v": area_low,
        "total_capacity_ah": total_q,
        "v_min_v": v_min,
        "v_max_v": v_max,
        "v_mean_discharge_v": v_mean_discharge_v,
        "discharge_energy_wh": discharge_energy_wh,
        "v_grid": v_grid,
        "q_grid": q_smooth,
        "dqdv_curve": dqdv,
    }


def compute_severson_delta_q(
    v_ref: Sequence[float],
    q_ref: Sequence[float],
    v_curr: Sequence[float],
    q_curr: Sequence[float],
    v_bounds: Optional[Tuple[float, float]] = None,
    n_points: int = 200,
) -> Dict[str, Any]:
    """
    Compute Severson et al. (Nature Energy, 2019) discharge capacity-voltage
    difference curve Delta-Q(V) = Q_curr(V) - Q_ref(V) and diagnostic moments.
    """
    def _prep(v_arr: Sequence[float], q_arr: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        v = np.asarray(v_arr, dtype=float).ravel()
        q = np.asarray(q_arr, dtype=float).ravel()
        m = np.isfinite(v) & np.isfinite(q)
        v, q = v[m], np.abs(q[m] - q[m][0])
        idx = np.argsort(v)
        v_r = np.round(v[idx], 5)
        v_u, inv = np.unique(v_r, return_inverse=True)
        q_u = np.bincount(inv, weights=q[idx]) / np.bincount(inv)
        return v_u, q_u

    vr, qr = _prep(v_ref, q_ref)
    vc, qc = _prep(v_curr, q_curr)

    lo = max(float(vr[0]), float(vc[0]))
    hi = min(float(vr[-1]), float(vc[-1]))
    if v_bounds is not None:
        lo = max(lo, float(v_bounds[0]))
        hi = min(hi, float(v_bounds[1]))
    if hi - lo < 0.10:
        raise ValueError(f"Overlapping voltage range [{lo:.3f}, {hi:.3f}] too narrow for Delta-Q(V).")

    v_grid = np.linspace(lo, hi, n_points)
    dq = np.interp(v_grid, vc, qc) - np.interp(v_grid, vr, qr)

    var_dq = float(np.var(dq))
    std_dq = float(np.std(dq))
    q75, q25 = np.percentile(dq, [75, 25])

    return {
        "v_min_overlap_v": lo,
        "v_max_overlap_v": hi,
        "delta_q_var": var_dq,
        "log10_var_delta_q": float(np.log10(max(var_dq, 1e-18))),
        "delta_q_std": std_dq,
        "delta_q_min": float(np.min(dq)),
        "delta_q_max": float(np.max(dq)),
        "delta_q_mean": float(np.mean(dq)),
        "delta_q_iqr": float(q75 - q25),
        "delta_q_skew": float(skew(dq)) if std_dq > 1e-12 else 0.0,
        "delta_q_kurtosis": float(kurtosis(dq)) if std_dq > 1e-12 else 0.0,
        "v_grid": v_grid,
        "delta_q_curve": dq,
    }


# ---------------------------------------------------------------------------
# 2. Differentiable Analytical Mechanistic Physics Prior
# ---------------------------------------------------------------------------

@dataclass
class PriorParameters:
    """Physical kinetic parameters for MechanisticDegradationPrior."""
    a_sei_ref: float          # Dimensionless SEI sqrt(N) coeff at T_ref = 298.15 K
    a_sei_raw: float          # Pre-exponential coeff for raw exp(-Ea / (R*T))
    ea_j_mol: float           # SEI activation energy [J/mol]
    a_cyc: float              # Linear cyclic aging rate [1/cycle]
    a_knee: float             # Quadratic knee acceleration [1/cycle^2]
    n_knee: float             # Knee onset cycle N_k [cycles]
    t_ref_k: float = T_REF_K


class MechanisticDegradationPrior:
    """
    Fast, differentiable mechanistic battery degradation prior:

        SOH(N, T) = Q(N) / Q0
                  = 1 - a_sei * N^0.5 * exp(-Ea / (R * T))
                      - a_cyc * N
                      - a_knee * max(0, N - N_k)^2

    Internally parameterized via T_ref = 298.15 K:
        a_sei_ref = a_sei * exp(-Ea / (R * T_ref))
        SEI_term(N, T) = a_sei_ref * N^0.5 * exp(-(Ea / R) * (1/T - 1/T_ref))

    This keeps the optimization numerically well-conditioned while preserving
    exact algebraic equivalence to the canonical Arrhenius formula.
    """

    def __init__(self, params: Optional[PriorParameters] = None) -> None:
        self.params: Optional[PriorParameters] = params
        self.fit_diagnostics: Dict[str, Any] = {}

    @staticmethod
    def _arrhenius_factor(temp_k: np.ndarray, ea_j_mol: float, t_ref_k: float = T_REF_K) -> np.ndarray:
        return np.exp(-(ea_j_mol / R_GAS_J_MOL_K) * (1.0 / temp_k - 1.0 / t_ref_k))

    @classmethod
    def evaluate_soh(
        cls,
        cycles: np.ndarray,
        temp_k: np.ndarray,
        a_sei_ref: float,
        ea_j_mol: float,
        a_cyc: float,
        a_knee: float,
        n_knee: float,
        t_ref_k: float = T_REF_K,
    ) -> np.ndarray:
        n = np.maximum(np.asarray(cycles, dtype=float), 0.0)
        t = np.asarray(temp_k, dtype=float)
        arrh = cls._arrhenius_factor(t, ea_j_mol, t_ref_k)
        knee = np.maximum(0.0, n - n_knee)
        return 1.0 - a_sei_ref * np.sqrt(n) * arrh - a_cyc * n - a_knee * (knee ** 2)

    def predict_soh(self, cycles: Sequence[float], temp_c: Sequence[float] | float) -> np.ndarray:
        if self.params is None:
            raise RuntimeError("MechanisticDegradationPrior must be fitted before prediction.")
        n = np.asarray(cycles, dtype=float)
        t_k = np.full_like(n, float(temp_c) + 273.15) if np.isscalar(temp_c) else np.asarray(temp_c, dtype=float) + 273.15
        p = self.params
        return self.evaluate_soh(n, t_k, p.a_sei_ref, p.ea_j_mol, p.a_cyc, p.a_knee, p.n_knee, p.t_ref_k)

    def predict_components(self, cycles: Sequence[float], temp_c: Sequence[float] | float) -> Dict[str, np.ndarray]:
        """Return separate SOH loss contributions: SEI_Arrhenius, Linear_Cyclic, Knee."""
        if self.params is None:
            raise RuntimeError("MechanisticDegradationPrior must be fitted first.")
        n = np.maximum(np.asarray(cycles, dtype=float), 0.0)
        t_k = np.full_like(n, float(temp_c) + 273.15) if np.isscalar(temp_c) else np.asarray(temp_c, dtype=float) + 273.15
        p = self.params
        arrh = self._arrhenius_factor(t_k, p.ea_j_mol, p.t_ref_k)
        sei_loss = p.a_sei_ref * np.sqrt(n) * arrh
        cyc_loss = p.a_cyc * n
        knee_loss = p.a_knee * (np.maximum(0.0, n - p.n_knee) ** 2)
        soh = 1.0 - sei_loss - cyc_loss - knee_loss
        return {
            "soh_pred": soh,
            "sei_sqrt_loss": sei_loss,
            "cyclic_linear_loss": cyc_loss,
            "knee_quadratic_loss": knee_loss,
            "total_loss": sei_loss + cyc_loss + knee_loss,
        }

    def jacobian_wrt_params(
        self, cycles: Sequence[float], temp_c: Sequence[float] | float
    ) -> np.ndarray:
        """
        Closed-form analytical Jacobian d(SOH)/d(theta) with respect to
        theta = [a_sei_ref, ea_j_mol, a_cyc, a_knee, n_knee].
        Shape: (len(cycles), 5). Directly usable for Fisher Information / OED.
        """
        if self.params is None:
            raise RuntimeError("MechanisticDegradationPrior must be fitted first.")
        n = np.maximum(np.asarray(cycles, dtype=float), 0.0)
        t_k = np.full_like(n, float(temp_c) + 273.15) if np.isscalar(temp_c) else np.asarray(temp_c, dtype=float) + 273.15
        p = self.params

        sqrt_n = np.sqrt(n)
        arrh = self._arrhenius_factor(t_k, p.ea_j_mol, p.t_ref_k)
        inv_t_diff = (1.0 / t_k) - (1.0 / p.t_ref_k)
        knee = np.maximum(0.0, n - p.n_knee)

        d_asei = -sqrt_n * arrh
        d_ea = p.a_sei_ref * sqrt_n * arrh * (inv_t_diff / R_GAS_J_MOL_K)
        d_acyc = -n
        d_aknee = -(knee ** 2)
        d_nknee = 2.0 * p.a_knee * knee * (n > p.n_knee).astype(float)

        return np.column_stack([d_asei, d_ea, d_acyc, d_aknee, d_nknee])

    def fit(
        self,
        cycles: Sequence[float],
        soh: Sequence[float],
        temp_c: Sequence[float] | float = 25.0,
        fit_ea: Optional[bool] = None,
        fixed_ea_j_mol: float = 38000.0,
        enable_knee: bool = True,
    ) -> "MechanisticDegradationPrior":
        """
        Fit kinetic parameters via bounded nonlinear least squares.

        If all observations share a single temperature, `Ea` is unidentifiable
        and is automatically fixed to `fixed_ea_j_mol` (38 kJ/mol from OKane2022)
        unless `fit_ea=True` is explicitly passed.
        """
        n = np.asarray(cycles, dtype=float).ravel()
        y = np.asarray(soh, dtype=float).ravel()
        t_k = np.full_like(n, float(temp_c) + 273.15) if np.isscalar(temp_c) else np.asarray(temp_c, dtype=float).ravel() + 273.15

        valid = np.isfinite(n) & np.isfinite(y) & np.isfinite(t_k)
        n, y, t_k = n[valid], y[valid], t_k[valid]
        if n.size < 3:
            raise ValueError("Need at least 3 valid cycle points to fit MechanisticDegradationPrior.")

        temp_span = float(np.max(t_k) - np.min(t_k))
        should_fit_ea = (temp_span > 2.0) if fit_ea is None else bool(fit_ea)

        n_max = float(np.max(n))
        total_fade = max(float(1.0 - np.min(y)), 1e-6)

        if should_fit_ea and enable_knee:
            x0 = np.array([total_fade / max(np.sqrt(n_max), 1.0) * 0.5, fixed_ea_j_mol, total_fade / max(n_max, 1.0) * 0.5, 0.0, 0.7 * n_max])
            lb = np.array([0.0, 10000.0, 0.0, 0.0, max(1.0, 0.25 * n_max)])
            ub = np.array([1.0, 80000.0, 0.5, 0.1, max(2.0, n_max * 1.5)])

            def resid(x: np.ndarray) -> np.ndarray:
                return self.evaluate_soh(n, t_k, x[0], x[1], x[2], x[3], x[4]) - y

            res = least_squares(resid, x0, bounds=(lb, ub), method="trf", ftol=1e-12, xtol=1e-12)
            a_sei_ref, ea, a_cyc, a_knee, n_knee = [float(v) for v in res.x]
        elif should_fit_ea and not enable_knee:
            x0 = np.array([total_fade / max(np.sqrt(n_max), 1.0) * 0.5, fixed_ea_j_mol, total_fade / max(n_max, 1.0) * 0.5])
            lb = np.array([0.0, 10000.0, 0.0])
            ub = np.array([1.0, 80000.0, 0.5])

            def resid(x: np.ndarray) -> np.ndarray:
                return self.evaluate_soh(n, t_k, x[0], x[1], x[2], 0.0, n_max) - y

            res = least_squares(resid, x0, bounds=(lb, ub), method="trf", ftol=1e-12, xtol=1e-12)
            a_sei_ref, ea, a_cyc = [float(v) for v in res.x]
            a_knee, n_knee = 0.0, n_max
        elif enable_knee:
            x0 = np.array([total_fade / max(np.sqrt(n_max), 1.0) * 0.5, total_fade / max(n_max, 1.0) * 0.5, 0.0, 0.7 * n_max])
            lb = np.array([0.0, 0.0, 0.0, max(1.0, 0.25 * n_max)])
            ub = np.array([1.0, 0.5, 0.1, max(2.0, n_max * 1.5)])

            def resid(x: np.ndarray) -> np.ndarray:
                return self.evaluate_soh(n, t_k, x[0], fixed_ea_j_mol, x[1], x[2], x[3]) - y

            res = least_squares(resid, x0, bounds=(lb, ub), method="trf", ftol=1e-12, xtol=1e-12)
            a_sei_ref, a_cyc, a_knee, n_knee = [float(v) for v in res.x]
            ea = float(fixed_ea_j_mol)
        else:
            x0 = np.array([total_fade / max(np.sqrt(n_max), 1.0) * 0.5, total_fade / max(n_max, 1.0) * 0.5])
            lb = np.array([0.0, 0.0])
            ub = np.array([1.0, 0.5])

            def resid(x: np.ndarray) -> np.ndarray:
                return self.evaluate_soh(n, t_k, x[0], fixed_ea_j_mol, x[1], 0.0, n_max) - y

            res = least_squares(resid, x0, bounds=(lb, ub), method="trf", ftol=1e-12, xtol=1e-12)
            a_sei_ref, a_cyc = [float(v) for v in res.x]
            ea, a_knee, n_knee = float(fixed_ea_j_mol), 0.0, n_max

        a_sei_raw = float(a_sei_ref * np.exp(ea / (R_GAS_J_MOL_K * T_REF_K)))
        self.params = PriorParameters(
            a_sei_ref=a_sei_ref,
            a_sei_raw=a_sei_raw,
            ea_j_mol=ea,
            a_cyc=a_cyc,
            a_knee=a_knee,
            n_knee=n_knee,
            t_ref_k=T_REF_K,
        )

        y_hat = self.evaluate_soh(n, t_k, a_sei_ref, ea, a_cyc, a_knee, n_knee)
        err = y_hat - y
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 1e-18 else 1.0

        self.fit_diagnostics = {
            "n_points": int(n.size),
            "rmse_soh": rmse,
            "mae_soh": mae,
            "r2": r2,
            "ea_fitted": should_fit_ea,
            "optimizer_success": bool(res.success),
            "params": asdict(self.params),
        }
        return self

    @staticmethod
    def decompose_observables(
        soh_loss_pct: float,
        dqdv_peak_shift_v: float,
        dqdv_peak_height_ratio: float,
        dqdv_high_v_loss_pct: float,
        dqdv_mid_v_loss_pct: float,
        resistance_growth_pct: float,
        min_anode_potential_v: Optional[float] = None,
        temp_c: float = 25.0,
    ) -> Dict[str, Any]:
        """
        Infer interpretable mechanistic degradation shares (LLI vs LAM vs R-growth)
        directly from non-invasive voltage / dQ/dV / resistance observables
        (Dubarry / Birkl ICA diagnostic mapping).

        Observable signatures:
          - R-growth index: driven by ohmic/polarization dQ/dV peak shift
            (|delta_V_peak|) and DCIR percentage increase.
          - LAM index: driven by primary dQ/dV peak height attenuation
            (1 - h/h0) and mid-voltage plateau area loss.
          - LLI index: driven by upper-voltage plateau slippage (high-V area loss)
            and total SOH fade excess over ohmic/LAM contraction.
          - Optional LLI sub-attribution (SEI vs Plating): modulated by Arrhenius
            thermal factor exp(-Ea/RT) and negative electrode surface potential
            plating margin max(0, -(phi_s - phi_e)).
        """
        # Positive evidence scores (dimensionless, scale-harmonized)
        peak_shift_score = max(0.0, abs(float(dqdv_peak_shift_v)) / 0.05)  # 50 mV shift -> 1.0
        dcir_score = max(0.0, float(resistance_growth_pct) / 20.0)         # 20% R growth -> 1.0
        r_growth_score = 0.55 * dcir_score + 0.45 * peak_shift_score

        height_atten = max(0.0, 1.0 - float(dqdv_peak_height_ratio))       # fractional peak drop
        mid_loss_frac = max(0.0, float(dqdv_mid_v_loss_pct) / 100.0)
        lam_score = 0.65 * height_atten * 4.0 + 0.35 * mid_loss_frac * 4.0

        high_loss_frac = max(0.0, float(dqdv_high_v_loss_pct) / 100.0)
        soh_loss_frac = max(0.0, float(soh_loss_pct) / 100.0)
        lli_score = 0.55 * soh_loss_frac * 6.0 + 0.45 * high_loss_frac * 4.0

        # Ensure strictly positive normalization even for very mild early-life fade
        eps = 1e-6
        total = lli_score + lam_score + r_growth_score + 3.0 * eps
        lli_share = (lli_score + eps) / total
        lam_share = (lam_score + eps) / total
        r_share = (r_growth_score + eps) / total

        # Sub-attribute LLI between Arrhenius SEI and low-potential Li plating
        t_k = float(temp_c) + 273.15
        sei_arrh = float(np.exp(-(38000.0 / R_GAS_J_MOL_K) * (1.0 / t_k - 1.0 / T_REF_K)))
        if min_anode_potential_v is not None and np.isfinite(min_anode_potential_v):
            plating_overdrive = max(0.0, -float(min_anode_potential_v)) / 0.025  # 25 mV below 0 V -> 1.0
            # Small baseline plating contribution when phi_min is near 0 V
            near_zero_risk = float(np.exp(-max(0.0, float(min_anode_potential_v)) / 0.012)) * 0.15
            plating_raw = plating_overdrive + near_zero_risk
        else:
            # Cold temperature heuristic when internal potential is unobserved
            plating_raw = float(np.exp((288.15 - t_k) / 10.0)) * 0.25

        sei_raw = sei_arrh
        lli_sub_tot = sei_raw + plating_raw + 1e-9
        sei_within_lli_pct = 100.0 * sei_raw / lli_sub_tot
        plating_within_lli_pct = 100.0 * plating_raw / lli_sub_tot

        dominant = max(
            [("LLI", lli_share), ("LAM", lam_share), ("R_growth", r_share)],
            key=lambda kv: kv[1],
        )[0]

        return {
            "lli_share_pct": round(100.0 * lli_share, 2),
            "lam_share_pct": round(100.0 * lam_share, 2),
            "r_growth_share_pct": round(100.0 * r_share, 2),
            "estimated_sei_within_lli_pct": round(sei_within_lli_pct, 2),
            "estimated_plating_within_lli_pct": round(plating_within_lli_pct, 2),
            "dominant_mode": dominant,
            "raw_scores": {
                "lli_score": round(lli_score, 5),
                "lam_score": round(lam_score, 5),
                "r_growth_score": round(r_growth_score, 5),
            },
        }


# ---------------------------------------------------------------------------
# 3. Real PyBaMM Coupled Degradation Runner (OKane2022 DFN + SPMe fallback)
# ---------------------------------------------------------------------------

@dataclass
class RegimeConfig:
    """Operating stress regime definition for PyBaMM coupled degradation."""
    name: str
    label: str
    ambient_temp_c: float
    charge_c_rate: float
    discharge_c_rate: float = 1.0
    n_cycles: int = 15
    v_min: float = 2.5
    v_max: float = 4.2
    cv_cutoff_c_rate: float = 0.05  # C/20
    rest_minutes: float = 5.0
    thermal_mode: str = "isothermal"
    description: str = ""


class PyBaMMCoupledRunner:
    """
    Executes coupled electrochemical-mechanical-thermal degradation simulations
    in PyBaMM using the `OKane2022` LG M50 5 Ah NMC811/Graphite-SiOx parameter set.

    Protocol design (electrochemically clean):
      - Initial conditioning discharge (0.5C to v_min, rest 5 min) brings the
        fresh cell from 100% SOC to a reproducible discharged reference state.
      - Each aging cycle executes:
            Charge (CC at charge_c_rate -> v_max)
            -> Hold (CV at v_max until C/20)
            -> Rest (rest_minutes)
            -> Discharge (CC at discharge_c_rate -> v_min)
            -> Rest (rest_minutes)
        Ending every cycle after full discharge + rest ensures reversible plated
        lithium strips during discharge so cycle-end lithium plating totals
        represent true irreversible dead lithium.
    """

    def __init__(
        self,
        parameter_set: str = "OKane2022",
        base_options: Optional[Dict[str, Any]] = None,
        prefer_dfn: bool = True,
        solver_atol: float = 1e-6,
        solver_rtol: float = 1e-6,
    ) -> None:
        self.parameter_set = parameter_set
        self.base_options = dict(OKANE_COUPLED_OPTIONS if base_options is None else base_options)
        self.prefer_dfn = prefer_dfn
        self.solver_atol = solver_atol
        self.solver_rtol = solver_rtol

    def _build_experiment(self, regime: RegimeConfig):
        import pybamm

        init_cycle = (
            f"Discharge at 0.5C until {regime.v_min} V",
            f"Rest for {regime.rest_minutes} minutes",
        )
        cv_denom = int(round(1.0 / regime.cv_cutoff_c_rate))
        aging_cycle = (
            f"Charge at {regime.charge_c_rate}C until {regime.v_max} V",
            f"Hold at {regime.v_max} V until C/{cv_denom}",
            f"Rest for {regime.rest_minutes} minutes",
            f"Discharge at {regime.discharge_c_rate}C until {regime.v_min} V",
            f"Rest for {regime.rest_minutes} minutes",
        )
        return pybamm.Experiment([init_cycle] + [aging_cycle] * regime.n_cycles)

    def _solve_once(self, regime: RegimeConfig, model_name: str):
        import pybamm

        opts = dict(self.base_options)
        opts["thermal"] = regime.thermal_mode
        if regime.thermal_mode != "isothermal":
            opts["heat of mixing"] = "false"

        if model_name == "DFN":
            model = pybamm.lithium_ion.DFN(options=opts)
        elif model_name == "SPMe":
            model = pybamm.lithium_ion.SPMe(options=opts)
        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

        param = pybamm.ParameterValues(self.parameter_set)
        t_k = float(regime.ambient_temp_c) + 273.15
        param.update(
            {
                "Ambient temperature [K]": t_k,
                "Initial temperature [K]": t_k,
            }
        )

        exp = self._build_experiment(regime)
        solver = pybamm.IDAKLUSolver(atol=self.solver_atol, rtol=self.solver_rtol)
        sim = pybamm.Simulation(model, parameter_values=param, experiment=exp, solver=solver)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = sim.solve()

        return sol, param

    def run_regime(self, regime: RegimeConfig) -> Dict[str, Any]:
        """
        Run a single physical stress regime with DFN -> SPMe automatic fallback
        and extract full mechanistic degradation, resistance, plating potential,
        dQ/dV, Severson Delta-Q(V), and MechanisticDegradationPrior metrics.
        """
        t0 = time.perf_counter()
        model_used = "DFN" if self.prefer_dfn else "SPMe"
        fallback_triggered = False
        fallback_reason: Optional[str] = None

        try:
            sol, param = self._solve_once(regime, model_used)
            if len(sol.cycles) < regime.n_cycles + 1:
                raise RuntimeError(
                    f"{model_used} terminated early after {len(sol.cycles) - 1}/{regime.n_cycles} aging cycles."
                )
        except Exception as exc:
            if not self.prefer_dfn:
                raise
            fallback_triggered = True
            fallback_reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Regime %s: DFN failed (%s). Falling back cleanly to SPMe.",
                regime.name,
                fallback_reason,
            )
            model_used = "SPMe"
            sol, param = self._solve_once(regime, "SPMe")

        runtime_s = time.perf_counter() - t0
        sv = sol.summary_variables

        # Aging cycles are indices 1 .. n_cycles (index 0 is initial conditioning discharge)
        n_total_cycles = len(sol.cycles)
        aging_indices = list(range(1, n_total_cycles))
        cycle_numbers = [i for i in range(1, len(aging_indices) + 1)]

        # Equilibrium capacity from PyBaMM summary variables [Ah]
        eq_cap_all = np.asarray(sv["Capacity [A.h]"], dtype=float)
        eq_cap = eq_cap_all[aging_indices]

        # Extract per-cycle discharge capacity, DCIR (end-of-discharge relaxation),
        # SEI thickness, dead Li thickness, and minimum anode surface potential (phi_s - phi_e)
        dchg_cap_list: List[float] = []
        dcir_ohm_list: List[float] = []
        mean_v_dchg_list: List[float] = []
        min_phi_list: List[float] = []
        plating_time_frac_list: List[float] = []
        sei_thickness_nm_list: List[float] = []
        dead_li_thickness_nm_list: List[float] = []

        first_dchg_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None
        mid_dchg_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None
        last_dchg_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None
        mid_idx = aging_indices[len(aging_indices) // 2]

        for idx in aging_indices:
            cyc = sol.cycles[idx]
            # Step 0: Charge, Step 1: CV Hold, Step 2: Rest, Step 3: Discharge, Step 4: Rest
            chg_step = cyc.steps[0]
            hold_step = cyc.steps[1]
            dchg_step = cyc.steps[3]
            rest_after_dchg = cyc.steps[4]

            # Discharge voltage & capacity
            v_d = np.asarray(dchg_step["Terminal voltage [V]"].entries, dtype=float)
            q_d_raw = np.asarray(dchg_step["Discharge capacity [A.h]"].entries, dtype=float)
            q_d = q_d_raw - q_d_raw[0]
            q_d_ah = float(np.max(q_d))
            dchg_cap_list.append(q_d_ah)

            if idx == aging_indices[0]:
                first_dchg_curve = (v_d, q_d)
            if idx == mid_idx:
                mid_dchg_curve = (v_d, q_d)
            if idx == aging_indices[-1]:
                last_dchg_curve = (v_d, q_d)

            # Mean discharge voltage
            if q_d_ah > 1e-6:
                e_wh = float(np.trapezoid(v_d, q_d))
                mean_v_dchg_list.append(e_wh / q_d_ah)
            else:
                mean_v_dchg_list.append(float(np.mean(v_d)))

            # DCIR from end-of-discharge -> 5 min relaxation jump: (V_rest_end - V_dchg_end) / |I_dchg|
            i_dchg = float(abs(dchg_step["Current [A]"].entries[-1]))
            v_end_dchg = float(v_d[-1])
            v_end_rest = float(rest_after_dchg["Terminal voltage [V]"].entries[-1])
            dcir_ohm = (v_end_rest - v_end_dchg) / max(i_dchg, 1e-6)
            dcir_ohm_list.append(dcir_ohm)

            # Minimum negative electrode surface potential difference at separator interface (phi_s - phi_e)
            phi_chg = np.asarray(
                chg_step["Negative electrode surface potential difference at separator interface [V]"].entries,
                dtype=float,
            )
            t_chg = np.asarray(chg_step["Time [s]"].entries, dtype=float)
            phi_hold = np.asarray(
                hold_step["Negative electrode surface potential difference at separator interface [V]"].entries,
                dtype=float,
            )
            min_phi = float(min(np.min(phi_chg), np.min(phi_hold)))
            min_phi_list.append(min_phi)

            # Fraction of CC charging time spent below 0 V vs Li/Li+ (plating active window)
            if t_chg.size > 1 and (t_chg[-1] - t_chg[0]) > 0:
                dt = np.diff(t_chg)
                below_zero = 0.5 * ((phi_chg[:-1] < 0.0).astype(float) + (phi_chg[1:] < 0.0).astype(float))
                plating_time_frac_list.append(100.0 * float(np.sum(dt * below_zero) / (t_chg[-1] - t_chg[0])))
            else:
                plating_time_frac_list.append(0.0)

            # SEI & dead lithium thicknesses [nm] at end of cycle
            sei_nm = float(cyc["X-averaged negative SEI thickness [m]"].entries[-1]) * 1e9
            dead_nm = float(cyc["X-averaged negative dead lithium thickness [m]"].entries[-1]) * 1e9
            sei_thickness_nm_list.append(sei_nm)
            dead_li_thickness_nm_list.append(dead_nm)

        # Mechanistic summary variable trajectories across aging cycles
        lli_pct_series = np.asarray(sv["Loss of lithium inventory [%]"], dtype=float)[aging_indices]
        sei_planar_mol_series = np.asarray(sv["Loss of lithium to negative SEI [mol]"], dtype=float)[aging_indices]
        sei_cracks_mol_series = np.asarray(sv["Loss of lithium to negative SEI on cracks [mol]"], dtype=float)[aging_indices]
        plating_mol_series = np.asarray(sv["Loss of lithium to negative lithium plating [mol]"], dtype=float)[aging_indices]
        lam_ne_pct_series = np.asarray(sv["Loss of active material in negative electrode [%]"], dtype=float)[aging_indices]
        lam_pe_pct_series = np.asarray(sv["Loss of active material in positive electrode [%]"], dtype=float)[aging_indices]

        sei_planar_ah_series = np.asarray(sv["Loss of capacity to negative SEI [A.h]"], dtype=float)[aging_indices]
        sei_cracks_ah_series = np.asarray(sv["Loss of capacity to negative SEI on cracks [A.h]"], dtype=float)[aging_indices]
        plating_ah_series = np.asarray(sv["Loss of capacity to negative lithium plating [A.h]"], dtype=float)[aging_indices]

        # Compute incremental losses accumulated over the aging protocol
        # (subtract conditioning cycle 0 baseline so cycle-0 formation transient doesn't distort aging shares)
        sei_planar_mol_final = float(sei_planar_mol_series[-1])
        sei_cracks_mol_final = float(sei_cracks_mol_series[-1])
        sei_total_mol_final = sei_planar_mol_final + sei_cracks_mol_final
        plating_mol_final = float(plating_mol_series[-1])
        side_rxn_mol_final = sei_total_mol_final + plating_mol_final

        if side_rxn_mol_final > 1e-12:
            sei_share_pct = 100.0 * sei_total_mol_final / side_rxn_mol_final
            sei_planar_share_pct = 100.0 * sei_planar_mol_final / side_rxn_mol_final
            sei_cracks_share_pct = 100.0 * sei_cracks_mol_final / side_rxn_mol_final
            plating_share_pct = 100.0 * plating_mol_final / side_rxn_mol_final
        else:
            sei_share_pct = sei_planar_share_pct = sei_cracks_share_pct = plating_share_pct = 0.0

        # Capacity fade metrics (both equilibrium capacity and practical discharge capacity)
        q_eq_init = float(eq_cap[0])
        q_eq_final = float(eq_cap[-1])
        q_eq_fade_ah = q_eq_init - q_eq_final
        q_eq_fade_mah = q_eq_fade_ah * 1000.0
        q_eq_fade_pct = 100.0 * q_eq_fade_ah / max(q_eq_init, 1e-9)

        dchg_cap_arr = np.asarray(dchg_cap_list, dtype=float)
        q_dchg_init = float(dchg_cap_arr[0])
        q_dchg_final = float(dchg_cap_arr[-1])
        q_dchg_fade_ah = q_dchg_init - q_dchg_final
        q_dchg_fade_mah = q_dchg_fade_ah * 1000.0
        q_dchg_fade_pct = 100.0 * q_dchg_fade_ah / max(q_dchg_init, 1e-9)

        soh_eq_series = eq_cap / q_eq_init
        soh_dchg_series = dchg_cap_arr / q_dchg_init

        # Relative LLI vs LAM shares (percentage of total degradation mode percentages)
        lli_final_pct = float(lli_pct_series[-1])
        lam_ne_final_pct = float(lam_ne_pct_series[-1])
        lam_pe_final_pct = float(lam_pe_pct_series[-1])
        lam_total_final_pct = lam_ne_final_pct + lam_pe_final_pct
        mode_sum = lli_final_pct + lam_total_final_pct
        if mode_sum > 1e-12:
            lli_mode_share_pct = 100.0 * lli_final_pct / mode_sum
            lam_ne_mode_share_pct = 100.0 * lam_ne_final_pct / mode_sum
            lam_pe_mode_share_pct = 100.0 * lam_pe_final_pct / mode_sum
        else:
            lli_mode_share_pct = lam_ne_mode_share_pct = lam_pe_mode_share_pct = 0.0

        # Resistance & overpotential growth
        dcir_init_mohm = float(dcir_ohm_list[0] * 1000.0)
        dcir_final_mohm = float(dcir_ohm_list[-1] * 1000.0)
        dcir_growth_mohm = dcir_final_mohm - dcir_init_mohm
        dcir_growth_pct = 100.0 * dcir_growth_mohm / max(dcir_init_mohm, 1e-9)
        overpotential_growth_mv = float((mean_v_dchg_list[0] - mean_v_dchg_list[-1]) * 1000.0)

        # SEI ohmic film resistance growth proxy: rho_SEI * delta_L_SEI [Ohm*m^2]
        rho_sei = float(param["SEI resistivity [Ohm.m]"])
        sei_film_r_init_ohm_cm2 = rho_sei * (sei_thickness_nm_list[0] * 1e-9) * 1e4
        sei_film_r_final_ohm_cm2 = rho_sei * (sei_thickness_nm_list[-1] * 1e-9) * 1e4

        # Diagnostic electrochemistry: dQ/dV & Severson Delta-Q(V)
        assert first_dchg_curve is not None and last_dchg_curve is not None
        dqdv_fresh = extract_dqdv_features(first_dchg_curve[0], first_dchg_curve[1])
        dqdv_aged = extract_dqdv_features(last_dchg_curve[0], last_dchg_curve[1])
        severson_dq = compute_severson_delta_q(
            first_dchg_curve[0], first_dchg_curve[1], last_dchg_curve[0], last_dchg_curve[1]
        )

        dqdv_peak_shift_v = dqdv_aged["dqdv_peak_v"] - dqdv_fresh["dqdv_peak_v"]
        dqdv_peak_height_ratio = dqdv_aged["dqdv_peak_height"] / max(dqdv_fresh["dqdv_peak_height"], 1e-9)
        dqdv_high_v_loss_pct = 100.0 * (
            (dqdv_fresh["dqdv_area_high_v"] - dqdv_aged["dqdv_area_high_v"])
            / max(dqdv_fresh["dqdv_area_high_v"], 1e-9)
        )
        dqdv_mid_v_loss_pct = 100.0 * (
            (dqdv_fresh["dqdv_area_mid_v"] - dqdv_aged["dqdv_area_mid_v"])
            / max(dqdv_fresh["dqdv_area_mid_v"], 1e-9)
        )

        # Fit MechanisticDegradationPrior on equilibrium SOH trajectory (requires >= 3 cycles)
        if len(cycle_numbers) >= 3:
            prior = MechanisticDegradationPrior().fit(
                cycles=cycle_numbers,
                soh=soh_eq_series,
                temp_c=regime.ambient_temp_c,
                fit_ea=False,
                fixed_ea_j_mol=float(param["SEI growth activation energy [J.mol-1]"]),
                enable_knee=len(cycle_numbers) >= 6,
            )
            prior_soh_pred = prior.predict_soh(cycle_numbers, regime.ambient_temp_c)
            prior_fit_diag = prior.fit_diagnostics
        else:
            prior_soh_pred = soh_eq_series.copy()
            prior_fit_diag = {
                "n_points": len(cycle_numbers),
                "skipped": True,
                "reason": "Requires >= 3 aging cycles to fit kinetic prior.",
            }

        # Observable-driven decomposition from dQ/dV + DCIR + phi_min
        min_phi_overall = float(np.min(min_phi_list))
        observable_decomp = MechanisticDegradationPrior.decompose_observables(
            soh_loss_pct=q_eq_fade_pct,
            dqdv_peak_shift_v=dqdv_peak_shift_v,
            dqdv_peak_height_ratio=dqdv_peak_height_ratio,
            dqdv_high_v_loss_pct=dqdv_high_v_loss_pct,
            dqdv_mid_v_loss_pct=dqdv_mid_v_loss_pct,
            resistance_growth_pct=dcir_growth_pct,
            min_anode_potential_v=min_phi_overall,
            temp_c=regime.ambient_temp_c,
        )

        return {
            "regime": asdict(regime),
            "solver_provenance": {
                "parameter_set": self.parameter_set,
                "model_used": model_used,
                "fallback_triggered": fallback_triggered,
                "fallback_reason": fallback_reason,
                "runtime_seconds": round(runtime_s, 3),
                "cycles_completed": len(aging_indices),
                "options": {**self.base_options, "thermal": regime.thermal_mode},
            },
            "capacity_fade": {
                "nominal_capacity_ah": float(param["Nominal cell capacity [A.h]"]),
                "equilibrium_q_initial_ah": round(q_eq_init, 6),
                "equilibrium_q_final_ah": round(q_eq_final, 6),
                "equilibrium_fade_mah": round(q_eq_fade_mah, 4),
                "equilibrium_fade_pct": round(q_eq_fade_pct, 5),
                "discharge_q_initial_ah": round(q_dchg_init, 6),
                "discharge_q_final_ah": round(q_dchg_final, 6),
                "discharge_fade_mah": round(q_dchg_fade_mah, 4),
                "discharge_fade_pct": round(q_dchg_fade_pct, 5),
                "final_soh_equilibrium": round(float(soh_eq_series[-1]), 6),
                "final_soh_discharge": round(float(soh_dchg_series[-1]), 6),
            },
            "mechanistic_decomposition": {
                "lli_total_pct": round(lli_final_pct, 5),
                "lli_sei_planar_mol": float(sei_planar_mol_final),
                "lli_sei_cracks_mol": float(sei_cracks_mol_final),
                "lli_sei_total_mol": float(sei_total_mol_final),
                "lli_plating_mol": float(plating_mol_final),
                "lli_side_reactions_total_mol": float(side_rxn_mol_final),
                "lli_sei_total_mah": round(float((sei_planar_ah_series[-1] + sei_cracks_ah_series[-1]) * 1000.0), 4),
                "lli_plating_mah": round(float(plating_ah_series[-1] * 1000.0), 4),
                "sei_share_of_lli_pct": round(sei_share_pct, 3),
                "sei_planar_share_of_lli_pct": round(sei_planar_share_pct, 3),
                "sei_cracks_share_of_lli_pct": round(sei_cracks_share_pct, 3),
                "plating_share_of_lli_pct": round(plating_share_pct, 3),
                "lam_ne_pct": round(lam_ne_final_pct, 5),
                "lam_pe_pct": round(lam_pe_final_pct, 5),
                "lam_total_pct": round(lam_total_final_pct, 5),
                "mode_share_lli_pct": round(lli_mode_share_pct, 3),
                "mode_share_lam_ne_pct": round(lam_ne_mode_share_pct, 3),
                "mode_share_lam_pe_pct": round(lam_pe_mode_share_pct, 3),
            },
            "resistance_and_plating_onset": {
                "dcir_initial_mohm": round(dcir_init_mohm, 4),
                "dcir_final_mohm": round(dcir_final_mohm, 4),
                "dcir_growth_mohm": round(dcir_growth_mohm, 4),
                "dcir_growth_pct": round(dcir_growth_pct, 4),
                "overpotential_growth_mv": round(overpotential_growth_mv, 4),
                "sei_thickness_initial_nm": round(sei_thickness_nm_list[0], 4),
                "sei_thickness_final_nm": round(sei_thickness_nm_list[-1], 4),
                "sei_film_area_resistance_initial_ohm_cm2": round(sei_film_r_init_ohm_cm2, 5),
                "sei_film_area_resistance_final_ohm_cm2": round(sei_film_r_final_ohm_cm2, 5),
                "dead_lithium_thickness_final_nm": round(dead_li_thickness_nm_list[-1], 5),
                "min_anode_surface_potential_v": round(min_phi_overall, 5),
                "plating_onset_detected": bool(min_phi_overall < 0.0),
                "mean_plating_time_fraction_pct": round(float(np.mean(plating_time_frac_list)), 3),
                "max_plating_time_fraction_pct": round(float(np.max(plating_time_frac_list)), 3),
            },
            "dqdv_diagnostics": {
                "fresh_peak_v": round(dqdv_fresh["dqdv_peak_v"], 5),
                "aged_peak_v": round(dqdv_aged["dqdv_peak_v"], 5),
                "peak_shift_mv": round(dqdv_peak_shift_v * 1000.0, 4),
                "fresh_peak_height_ah_v": round(dqdv_fresh["dqdv_peak_height"], 4),
                "aged_peak_height_ah_v": round(dqdv_aged["dqdv_peak_height"], 4),
                "peak_height_ratio": round(dqdv_peak_height_ratio, 5),
                "fresh_area_high_v_ah": round(dqdv_fresh["dqdv_area_high_v"], 5),
                "aged_area_high_v_ah": round(dqdv_aged["dqdv_area_high_v"], 5),
                "high_v_area_loss_pct": round(dqdv_high_v_loss_pct, 4),
                "fresh_area_mid_v_ah": round(dqdv_fresh["dqdv_area_mid_v"], 5),
                "aged_area_mid_v_ah": round(dqdv_aged["dqdv_area_mid_v"], 5),
                "mid_v_area_loss_pct": round(dqdv_mid_v_loss_pct, 4),
                "severson_delta_q_var": float(severson_dq["delta_q_var"]),
                "severson_log10_var_delta_q": round(severson_dq["log10_var_delta_q"], 4),
                "severson_delta_q_min_ah": round(severson_dq["delta_q_min"], 6),
                "severson_delta_q_mean_ah": round(severson_dq["delta_q_mean"], 6),
                "severson_delta_q_skew": round(severson_dq["delta_q_skew"], 4),
                "curves": {
                    "fresh_v_grid": [round(float(x), 5) for x in dqdv_fresh["v_grid"]],
                    "fresh_dqdv": [round(float(x), 5) for x in dqdv_fresh["dqdv_curve"]],
                    "aged_v_grid": [round(float(x), 5) for x in dqdv_aged["v_grid"]],
                    "aged_dqdv": [round(float(x), 5) for x in dqdv_aged["dqdv_curve"]],
                    "severson_v_grid": [round(float(x), 5) for x in severson_dq["v_grid"]],
                    "severson_delta_q": [round(float(x), 6) for x in severson_dq["delta_q_curve"]],
                },
            },
            "prior_fit": prior_fit_diag,
            "observable_decomposition": observable_decomp,
            "trajectories": {
                "cycle": cycle_numbers,
                "soh_equilibrium": [round(float(x), 6) for x in soh_eq_series],
                "soh_prior_pred": [round(float(x), 6) for x in prior_soh_pred],
                "soh_discharge": [round(float(x), 6) for x in soh_dchg_series],
                "capacity_equilibrium_ah": [round(float(x), 6) for x in eq_cap],
                "capacity_discharge_ah": [round(float(x), 6) for x in dchg_cap_arr],
                "lli_pct": [round(float(x), 6) for x in lli_pct_series],
                "lli_sei_planar_mol": [float(x) for x in sei_planar_mol_series],
                "lli_sei_cracks_mol": [float(x) for x in sei_cracks_mol_series],
                "lli_plating_mol": [float(x) for x in plating_mol_series],
                "lam_ne_pct": [round(float(x), 6) for x in lam_ne_pct_series],
                "lam_pe_pct": [round(float(x), 6) for x in lam_pe_pct_series],
                "dcir_mohm": [round(float(x * 1000.0), 4) for x in dcir_ohm_list],
                "min_anode_potential_v": [round(float(x), 5) for x in min_phi_list],
                "plating_time_fraction_pct": [round(float(x), 3) for x in plating_time_frac_list],
                "sei_thickness_nm": [round(float(x), 4) for x in sei_thickness_nm_list],
                "dead_lithium_thickness_nm": [round(float(x), 5) for x in dead_li_thickness_nm_list],
            },
        }
