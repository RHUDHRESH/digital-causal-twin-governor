"""
Unified Multi-Chemistry Battery Data Lakehouse Consolidation Pipeline (DCTG).

Ingests ALL real raw battery aging datasets from 6 independent laboratories:
  1. NASA PCoE (.mat): 8 LCO 18650 cells with full charge, discharge, and EIS (Re, Rct)
  2. CALB (BatteryLife .pkl): 27 NMC 58 Ah industrial prismatic cells (0°C, 25°C, 35°C, 45°C)
  3. CALCE (BatteryLife .pkl): 13 LCO prismatic cells (1.1 Ah & 1.35 Ah, 25°C)
  4. HNEI (BatteryLife .pkl): 14 NMC-LCO 18650 cells (2.8 Ah, 25°C)
  5. SNL (BatteryLife .pkl): 61 LFP / NCA / NMC 18650 cells (15°C, 25°C, 35°C)
  6. UL_PUR (BatteryLife .pkl): 10 NCA 18650 cells (3.4 Ah, 23°C)

Produces canonical, unit-checked, physics-validated Parquet lakehouse tables:
  - data/consolidated/cycles.parquet
  - data/consolidated/cells_summary.parquet
  - data/consolidated/early_life_features.parquet
  - data/consolidated/nasa_eis.parquet
  - data/consolidated/consolidation_report.json
  - artifacts/figures/lakehouse_multichem_overview.png

Strictly enforces `CYCLE_REQUIRED_COLUMNS` and `PHYSICAL_BOUNDS` from `src/dctg/schemas.py`.
Zero synthetic/fabricated data. Every dropped corrupt cycle is logged transparently.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import kurtosis, skew

# Ensure project root is importable when executed as script or module
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dctg.schemas import CYCLE_REQUIRED_COLUMNS, PHYSICAL_BOUNDS


# ---------------------------------------------------------------------------
# Chemistry-appropriate voltage windows for Incremental Capacity (dQ/dV)
# ---------------------------------------------------------------------------
DQDV_BANDS_BY_CHEMISTRY: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
    # (high_v_band, mid_v_band) in Volts
    "LFP": ((3.20, 3.60), (2.80, 3.20)),
    "LCO": ((3.80, 4.35), (3.40, 3.80)),
    "NMC": ((3.80, 4.35), (3.40, 3.80)),
    "NCA": ((3.80, 4.35), (3.40, 3.80)),
    "NMC_LCO": ((3.80, 4.35), (3.40, 3.80)),
}

CHEMISTRY_COLORS: Dict[str, str] = {
    "LCO": "#1f77b4",      # steel blue
    "NMC": "#d62728",      # crimson
    "NCA": "#ff7f0e",      # amber orange
    "LFP": "#2ca02c",      # emerald green
    "NMC_LCO": "#9467bd",  # violet
}


# ---------------------------------------------------------------------------
# Fast, Sparse-Safe Incremental Capacity (dQ/dV) & Severson Delta-Q(V)
# ---------------------------------------------------------------------------
def extract_dqdv_cycle_metrics(
    voltage: np.ndarray,
    capacity: np.ndarray,
    chemistry: str,
    v_grid_points: int = 120,
    savgol_window: int = 15,
    savgol_polyorder: int = 3,
) -> Dict[str, float]:
    """
    Extract Savitzky-Golay smoothed Incremental Capacity (dQ/dV) diagnostics,
    mean discharge voltage, and discharge energy from a single discharge curve.

    Handles both densely sampled (NASA/CALCE/HNEI/CALB) and sparsely sampled
    fast-discharge curves (SNL 3C LFP with 6-15 points) without artifacts.
    """
    v = np.asarray(voltage, dtype=float).ravel()
    q = np.asarray(capacity, dtype=float).ravel()
    valid = np.isfinite(v) & np.isfinite(q)
    v, q = v[valid], q[valid]

    if v.size < 2:
        raise ValueError("Fewer than 2 finite points in discharge curve.")

    # Normalize capacity to start at 0 along the discharge
    q_norm = np.abs(q - q[0])
    total_q = float(np.max(q_norm))

    # Integrated discharge energy [Wh] and capacity-weighted mean voltage [V]
    if total_q > 1e-9:
        q_order = np.argsort(q_norm)
        discharge_energy_wh = float(np.trapezoid(v[q_order], q_norm[q_order]))
        v_mean_discharge_v = float(discharge_energy_wh / total_q)
    else:
        discharge_energy_wh = 0.0
        v_mean_discharge_v = float(np.mean(v))

    v_min = float(np.min(v))
    v_max = float(np.max(v))

    high_band, mid_band = DQDV_BANDS_BY_CHEMISTRY.get(
        chemistry, ((3.80, 4.35), (3.40, 3.80))
    )

    # Sort by increasing voltage and collapse near-duplicate voltage entries
    order = np.argsort(v)
    v_sorted = v[order]
    q_sorted = q_norm[order]
    v_rounded = np.round(v_sorted, 5)
    v_uniq, inv_idx = np.unique(v_rounded, return_inverse=True)

    if v_uniq.size < 4 or (v_max - v_min) < 0.08 or total_q <= 1e-9:
        # Degenerate or ultra-sparse (<4 unique voltages) fallback:
        # still return valid voltage/energy and simple finite-difference peak estimate
        if v_uniq.size >= 2 and (v_max - v_min) >= 0.02:
            q_uniq = np.bincount(inv_idx, weights=q_sorted) / np.bincount(inv_idx)
            dv_arr = np.diff(v_uniq)
            dq_arr = np.abs(np.diff(q_uniq))
            mask_dv = dv_arr > 1e-4
            if np.any(mask_dv):
                rates = dq_arr[mask_dv] / dv_arr[mask_dv]
                v_mids = 0.5 * (v_uniq[:-1][mask_dv] + v_uniq[1:][mask_dv])
                best = int(np.argmax(rates))
                pk_v = float(v_mids[best])
                pk_h = float(rates[best])
            else:
                pk_v = v_mean_discharge_v
                pk_h = total_q / max(v_max - v_min, 0.05)

            def _band_lin(lo_b: float, hi_b: float) -> float:
                lo = max(v_min, lo_b)
                hi = min(v_max, hi_b)
                if hi <= lo:
                    return 0.0
                return float(abs(np.interp(hi, v_uniq, q_uniq) - np.interp(lo, v_uniq, q_uniq)))

            area_high = _band_lin(*high_band)
            area_mid = _band_lin(*mid_band)
        else:
            pk_v = v_mean_discharge_v
            pk_h = 0.0
            area_high = 0.0
            area_mid = 0.0

        return {
            "dqdv_peak_v": pk_v,
            "dqdv_peak_height": pk_h,
            "dqdv_area_high_v": area_high,
            "dqdv_area_mid_v": area_mid,
            "v_min_v": v_min,
            "v_max_v": v_max,
            "v_mean_discharge_v": v_mean_discharge_v,
            "discharge_energy_wh": max(0.0, discharge_energy_wh),
        }

    q_uniq = np.bincount(inv_idx, weights=q_sorted) / np.bincount(inv_idx)

    # Interpolate Q(V) onto uniform voltage grid
    n_pts = v_grid_points if v_uniq.size >= 15 else max(45, min(v_grid_points, v_uniq.size * 6))
    v_grid = np.linspace(float(v_uniq[0]), float(v_uniq[-1]), n_pts)
    q_grid = np.interp(v_grid, v_uniq, q_uniq)
    dv = float(v_grid[1] - v_grid[0])

    # Adaptive odd Savitzky-Golay window
    win = min(savgol_window, n_pts if n_pts % 2 == 1 else n_pts - 1)
    if win % 2 == 0:
        win -= 1
    poly = min(savgol_polyorder, max(1, win - 2))
    win = max(win, poly + 2 if (poly + 2) % 2 == 1 else poly + 3)

    q_smooth = savgol_filter(q_grid, window_length=win, polyorder=poly)
    dqdv_raw = np.abs(savgol_filter(q_grid, window_length=win, polyorder=poly, deriv=1, delta=dv))
    win2 = max(5, (win // 2) | 1)
    if win2 >= n_pts:
        win2 = n_pts if n_pts % 2 == 1 else n_pts - 1
    dqdv = np.maximum(0.0, savgol_filter(dqdv_raw, window_length=win2, polyorder=min(2, win2 - 1)))

    # Interior peak localization (trim 3% edge margins to avoid endpoint artifacts)
    margin = min(0.02, 0.08 * (v_max - v_min))
    interior_mask = (v_grid >= v_min + margin) & (v_grid <= v_max - margin)
    if np.sum(interior_mask) < 5:
        interior_mask = np.ones_like(v_grid, dtype=bool)
    v_int = v_grid[interior_mask]
    dqdv_int = dqdv[interior_mask]

    max_dqdv = float(np.max(dqdv_int))
    peaks_idx, _ = find_peaks(
        dqdv_int,
        prominence=0.05 * (max_dqdv + 1e-12),
        distance=max(3, n_pts // 25),
    )
    if peaks_idx.size > 0:
        best_idx = int(peaks_idx[np.argmax(dqdv_int[peaks_idx])])
    else:
        best_idx = int(np.argmax(dqdv_int))

    dqdv_peak_v = float(v_int[best_idx])
    dqdv_peak_height = float(dqdv_int[best_idx])

    def _band_capacity(v_lo: float, v_hi: float) -> float:
        lo = max(v_min, v_lo)
        hi = min(v_max, v_hi)
        if hi <= lo:
            return 0.0
        q_lo = float(np.interp(lo, v_grid, q_smooth))
        q_hi = float(np.interp(hi, v_grid, q_smooth))
        return float(abs(q_hi - q_lo))

    return {
        "dqdv_peak_v": dqdv_peak_v,
        "dqdv_peak_height": dqdv_peak_height,
        "dqdv_area_high_v": _band_capacity(*high_band),
        "dqdv_area_mid_v": _band_capacity(*mid_band),
        "v_min_v": v_min,
        "v_max_v": v_max,
        "v_mean_discharge_v": v_mean_discharge_v,
        "discharge_energy_wh": max(0.0, discharge_energy_wh),
    }


def compute_severson_delta_q_stats(
    v_ref: np.ndarray,
    q_ref: np.ndarray,
    v_curr: np.ndarray,
    q_curr: np.ndarray,
    n_points: int = 200,
) -> Optional[Dict[str, float]]:
    """
    Compute Severson et al. (Nature Energy, 2019) Delta-Q(V) = Q_curr(V) - Q_ref(V)
    statistical features over the shared discharge voltage window.
    """
    def _prep(v_arr: np.ndarray, q_arr: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        v = np.asarray(v_arr, dtype=float).ravel()
        q = np.asarray(q_arr, dtype=float).ravel()
        m = np.isfinite(v) & np.isfinite(q)
        v, q = v[m], q[m]
        if v.size < 4:
            return None
        q = np.abs(q - q[0])
        idx = np.argsort(v)
        v_r = np.round(v[idx], 5)
        v_u, inv = np.unique(v_r, return_inverse=True)
        if v_u.size < 4:
            return None
        q_u = np.bincount(inv, weights=q[idx]) / np.bincount(inv)
        return v_u, q_u

    p_ref = _prep(v_ref, q_ref)
    p_cur = _prep(v_curr, q_curr)
    if p_ref is None or p_cur is None:
        return None
    vr, qr = p_ref
    vc, qc = p_cur

    lo = max(float(vr[0]), float(vc[0]))
    hi = min(float(vr[-1]), float(vc[-1]))
    if hi - lo < 0.10:
        return None

    v_grid = np.linspace(lo, hi, n_points)
    dq = np.interp(v_grid, vc, qc) - np.interp(v_grid, vr, qr)

    var_dq = float(np.var(dq))
    std_dq = float(np.std(dq))
    q75, q25 = np.percentile(dq, [75, 25])
    return {
        "log10_var": float(np.log10(max(var_dq, 1e-18))),
        "min": float(np.min(dq)),
        "mean": float(np.mean(dq)),
        "std": std_dq,
        "skew": float(skew(dq)) if std_dq > 1e-12 else 0.0,
        "kurtosis": float(kurtosis(dq)) if std_dq > 1e-12 else 0.0,
        "iqr": float(q75 - q25),
    }


def estimate_dcir_from_cycle(
    voltage: np.ndarray,
    current: np.ndarray,
    time_s: Optional[np.ndarray] = None,
) -> Tuple[float, str]:
    """
    Estimate per-cycle DC Internal Resistance (DCIR = |dV / dI|) from sharp
    current transitions in real cycling telemetry.

    Priority:
      1. Discharge-onset current step (rest/charge -> active discharge, dV < 0)
      2. End-of-discharge relaxation step (active discharge -> rest, dV > 0)
      3. Charge-onset current step (rest -> active charge, dV > 0)
    Strictly checked against PHYSICAL_BOUNDS['internal_resistance_ohm'].
    """
    v = np.asarray(voltage, dtype=float).ravel()
    i_arr = np.asarray(current, dtype=float).ravel()
    n = min(v.size, i_arr.size)
    if n < 3:
        return float("nan"), "none"
    v, i_arr = v[:n], i_arr[:n]

    i_scale = float(np.nanmax(np.abs(i_arr)))
    if not np.isfinite(i_scale) or i_scale < 1e-3:
        return float("nan"), "none"

    dv = np.diff(v)
    di = np.diff(i_arr)
    if time_s is not None and len(time_s) >= n:
        t = np.asarray(time_s[:n], dtype=float)
        dt = np.diff(t)
    else:
        dt = np.ones_like(di)

    r_lo, r_hi = PHYSICAL_BOUNDS["internal_resistance_ohm"]

    def _pick(mask: np.ndarray, max_dt: float) -> Optional[float]:
        valid_m = mask & np.isfinite(dv) & np.isfinite(di) & (np.abs(di) > 0.15 * i_scale) & (dt >= 0.0) & (dt <= max_dt)
        idxs = np.where(valid_m)[0]
        if idxs.size == 0:
            return None
        # Prefer shortest dt step to minimize OCV polarization contamination
        best = idxs[int(np.argmin(dt[idxs]))]
        r_val = float(abs(dv[best] / di[best]))
        if r_lo <= r_val <= r_hi:
            return r_val
        return None

    # 1. Discharge onset: I[k] >= -0.05*I_scale and I[k+1] <= -0.20*I_scale and dV < 0
    m_dchg_on = (i_arr[:-1] >= -0.05 * i_scale) & (i_arr[1:] <= -0.20 * i_scale) & (dv < -1e-4)
    for max_dt in (60.0, 300.0):
        r = _pick(m_dchg_on, max_dt)
        if r is not None:
            return r, "dcir_discharge_onset"

    # 2. Discharge relaxation: I[k] <= -0.20*I_scale and |I[k+1]| <= 0.05*I_scale and dV > 0
    m_dchg_off = (i_arr[:-1] <= -0.20 * i_scale) & (np.abs(i_arr[1:]) <= 0.05 * i_scale) & (dv > 1e-4)
    for max_dt in (60.0, 300.0):
        r = _pick(m_dchg_off, max_dt)
        if r is not None:
            return r, "dcir_discharge_relax"

    # 3. Charge onset: |I[k]| <= 0.05*I_scale and I[k+1] >= 0.20*I_scale and dV > 0
    m_chg_on = (np.abs(i_arr[:-1]) <= 0.05 * i_scale) & (i_arr[1:] >= 0.20 * i_scale) & (dv > 1e-4)
    for max_dt in (60.0, 300.0):
        r = _pick(m_chg_on, max_dt)
        if r is not None:
            return r, "dcir_charge_onset"

    return float("nan"), "none"


# ---------------------------------------------------------------------------
# Robust EOL80 Detection & Early-Life Feature Extraction (Zero Leakage)
# ---------------------------------------------------------------------------
def detect_robust_eol80(cycle_indices: np.ndarray, soh_vals: np.ndarray) -> Optional[int]:
    """
    Identify the first cycle where SOH drops <= 0.80 robustly, rejecting
    isolated single-cycle interruption/sensor glitches (e.g., NASA B0026 cycle 6).
    """
    n = len(soh_vals)
    if n == 0:
        return None
    below = np.where(soh_vals <= 0.80)[0]
    if below.size == 0:
        return None
    for idx in below:
        if idx + 1 < n:
            # Confirmed if next cycle stays <= 0.815 OR rolling 3-cycle median <= 0.805
            win = soh_vals[idx : min(n, idx + 3)]
            if soh_vals[idx + 1] <= 0.815 or float(np.median(win)) <= 0.805:
                return int(cycle_indices[idx])
        else:
            # Final cycle: confirm if trend in last 3 cycles is near/below 0.82
            win = soh_vals[max(0, n - 3) : n]
            if float(np.median(win)) <= 0.82:
                return int(cycle_indices[idx])
    return None


def _pick_nearest_cycle(
    available_cycles: List[int],
    target: int,
    lo: int,
    hi: int,
) -> Optional[int]:
    cands = [c for c in available_cycles if lo <= c <= hi]
    if not cands:
        return None
    return min(cands, key=lambda c: (abs(c - target), c))


def _ols_slope_intercept(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3 or np.ptp(x) < 1e-9:
        return float("nan"), float("nan")
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    denom = float(np.sum((x - xm) ** 2))
    if denom < 1e-12:
        return float("nan"), float("nan")
    slope = float(np.sum((x - xm) * (y - ym)) / denom)
    intercept = ym - slope * xm
    return slope, intercept


def build_early_life_features_for_cell(
    cell_meta: Dict[str, Any],
    cell_cycles_df: pd.DataFrame,
    early_curves: Dict[int, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """
    Build strictly ZERO-LEAKAGE early-life features for a single cell.
    - 25-cycle window features strictly use cycle_index <= 28
    - 50-cycle window features strictly use cycle_index <= 55
    - 100-cycle window features strictly use cycle_index <= 105
    """
    df = cell_cycles_df.sort_values("cycle_index").reset_index(drop=True)
    cyc_arr = df["cycle_index"].to_numpy(dtype=int)
    soh_arr = df["soh"].to_numpy(dtype=float)

    avail_curve_cycles = sorted(early_curves.keys())

    # Strictly filter DataFrames by cycle window to make future leakage impossible
    df_10 = df[df["cycle_index"] <= 10]
    df_25 = df[df["cycle_index"] <= 28]
    df_50 = df[df["cycle_index"] <= 55]
    df_100 = df[df["cycle_index"] <= 105]

    feat: Dict[str, Any] = {
        "cell_id": cell_meta["cell_id"],
        "source_dataset": cell_meta["source_dataset"],
        "chemistry": cell_meta["chemistry"],
        "form_factor": cell_meta["form_factor"],
        "nominal_capacity_ah": cell_meta["nominal_capacity_ah"],
        "initial_capacity_ah": cell_meta["initial_capacity_ah"],
        "ambient_temp_c": cell_meta["ambient_temp_c"],
        "dod": cell_meta["dod"],
        "total_cycles_observed": cell_meta["n_valid_cycles"],
        "cycle_life_eol80": cell_meta["cycle_life_eol80"],
        "log10_cycle_life_eol80": (
            float(np.log10(cell_meta["cycle_life_eol80"]))
            if pd.notna(cell_meta["cycle_life_eol80"]) and cell_meta["cycle_life_eol80"] > 0
            else float("nan")
        ),
        "official_life_label": cell_meta["official_life_label"],
        "is_censored": cell_meta["is_censored"],
        "eol_source": cell_meta["eol_source"],
    }

    # --- Severson Delta-Q(V) features for 3 early horizons: (25-5), (50-5), (100-10) ---
    windows = [
        ("25_5", 5, 2, 8, 25, 20, 28),
        ("50_5", 5, 2, 8, 50, 45, 55),
        ("100_10", 10, 5, 15, 100, 90, 105),
    ]
    for tag, t_ref, r_lo, r_hi, t_cur, c_lo, c_hi in windows:
        c_ref = _pick_nearest_cycle(avail_curve_cycles, t_ref, r_lo, r_hi)
        c_cur = _pick_nearest_cycle(avail_curve_cycles, t_cur, c_lo, c_hi)
        stats = None
        if c_ref is not None and c_cur is not None and c_cur > c_ref:
            v_r, q_r = early_curves[c_ref]
            v_c, q_c = early_curves[c_cur]
            stats = compute_severson_delta_q_stats(v_r, q_r, v_c, q_c)

        q0 = float(cell_meta["initial_capacity_ah"])
        log10_q0 = float(np.log10(max(q0, 1e-9)))
        feat[f"dq_{tag}_ref_cycle"] = float(c_ref) if c_ref is not None else float("nan")
        feat[f"dq_{tag}_curr_cycle"] = float(c_cur) if c_cur is not None else float("nan")
        for k in ("log10_var", "min", "mean", "std", "skew", "kurtosis", "iqr"):
            feat[f"dq_{tag}_{k}"] = stats[k] if stats is not None else float("nan")
        # Capacity-normalized (scale-invariant across 1.1 Ah 18650 -> 58 Ah EV prismatic)
        if stats is not None:
            feat[f"dq_{tag}_norm_log10_var"] = stats["log10_var"] - 2.0 * log10_q0
            feat[f"dq_{tag}_norm_min"] = stats["min"] / q0
            feat[f"dq_{tag}_norm_mean"] = stats["mean"] / q0
            feat[f"dq_{tag}_norm_std"] = stats["std"] / q0
            feat[f"dq_{tag}_norm_iqr"] = stats["iqr"] / q0
        else:
            for k in ("log10_var", "min", "mean", "std", "iqr"):
                feat[f"dq_{tag}_norm_{k}"] = float("nan")

    # --- Early SOH checkpoints & fade slopes (zero leakage) ---
    def _soh_near(sub_df: pd.DataFrame, target: int, lo: int, hi: int) -> float:
        m = sub_df[(sub_df["cycle_index"] >= lo) & (sub_df["cycle_index"] <= hi)]
        if m.empty:
            return float("nan")
        idx = (m["cycle_index"] - target).abs().idxmin()
        return float(m.loc[idx, "soh"])

    feat["soh_c5"] = _soh_near(df_10, 5, 1, 8)
    feat["soh_c25"] = _soh_near(df_25, 25, 20, 28)
    feat["soh_c50"] = _soh_near(df_50, 50, 45, 55)
    feat["soh_c100"] = _soh_near(df_100, 100, 90, 105)

    # Fade slopes strictly within each horizon
    m_5_25 = df_25[(df_25["cycle_index"] >= 5) & (df_25["cycle_index"] <= 25)]
    m_5_50 = df_50[(df_50["cycle_index"] >= 5) & (df_50["cycle_index"] <= 50)]
    m_10_100 = df_100[(df_100["cycle_index"] >= 10) & (df_100["cycle_index"] <= 100)]

    s25, i25 = _ols_slope_intercept(m_5_25["cycle_index"].to_numpy(float), m_5_25["soh"].to_numpy(float))
    s50, i50 = _ols_slope_intercept(m_5_50["cycle_index"].to_numpy(float), m_5_50["soh"].to_numpy(float))
    s100, i100 = _ols_slope_intercept(m_10_100["cycle_index"].to_numpy(float), m_10_100["soh"].to_numpy(float))

    feat["cap_fade_slope_5_25"] = s25
    feat["cap_fade_slope_5_50"] = s50
    feat["cap_fade_intercept_5_50"] = i50
    feat["cap_fade_slope_10_100"] = s100
    feat["cap_fade_intercept_10_100"] = i100

    if not m_5_50.empty and np.isfinite(feat["soh_c5"]):
        feat["soh_max_minus_c5_50"] = float(m_5_50["soh"].max() - feat["soh_c5"])
    else:
        feat["soh_max_minus_c5_50"] = float("nan")

    # --- Early dQ/dV peak shift, height attenuation, plateau area ratios ---
    def _med_col(sub: pd.DataFrame, col: str) -> float:
        vals = sub[col].dropna().to_numpy(dtype=float)
        return float(np.median(vals)) if vals.size > 0 else float("nan")

    df_early_ref5 = df_10[df_10["cycle_index"] <= 7]
    df_early_ref10 = df_10[(df_10["cycle_index"] >= 5) & (df_10["cycle_index"] <= 15)] if not df_10.empty else df_10
    df_around50 = df_50[(df_50["cycle_index"] >= 45) & (df_50["cycle_index"] <= 55)]
    df_around100 = df_100[(df_100["cycle_index"] >= 90) & (df_100["cycle_index"] <= 105)]

    pk_v_early = _med_col(df_early_ref5, "dqdv_peak_v")
    pk_h_early = _med_col(df_early_ref5, "dqdv_peak_height")
    ah_early = _med_col(df_early_ref5, "dqdv_area_high_v")
    am_early = _med_col(df_early_ref5, "dqdv_area_mid_v")

    pk_v_10 = _med_col(df_early_ref10, "dqdv_peak_v")
    pk_h_10 = _med_col(df_early_ref10, "dqdv_peak_height")
    ah_10 = _med_col(df_early_ref10, "dqdv_area_high_v")
    am_10 = _med_col(df_early_ref10, "dqdv_area_mid_v")

    pk_v_50 = _med_col(df_around50, "dqdv_peak_v")
    pk_h_50 = _med_col(df_around50, "dqdv_peak_height")
    ah_50 = _med_col(df_around50, "dqdv_area_high_v")
    am_50 = _med_col(df_around50, "dqdv_area_mid_v")

    pk_v_100 = _med_col(df_around100, "dqdv_peak_v")
    pk_h_100 = _med_col(df_around100, "dqdv_peak_height")
    ah_100 = _med_col(df_around100, "dqdv_area_high_v")
    am_100 = _med_col(df_around100, "dqdv_area_mid_v")

    feat["dqdv_peak_v_early"] = pk_v_early
    feat["dqdv_peak_height_early"] = pk_h_early
    feat["dqdv_peak_v_shift_50_5"] = pk_v_50 - pk_v_early if np.isfinite(pk_v_50) and np.isfinite(pk_v_early) else float("nan")
    feat["dqdv_peak_height_ratio_50_5"] = pk_h_50 / pk_h_early if np.isfinite(pk_h_50) and np.isfinite(pk_h_early) and pk_h_early > 1e-6 else float("nan")
    feat["dqdv_area_high_ratio_50_5"] = ah_50 / ah_early if np.isfinite(ah_50) and np.isfinite(ah_early) and ah_early > 1e-6 else float("nan")
    feat["dqdv_area_mid_ratio_50_5"] = am_50 / am_early if np.isfinite(am_50) and np.isfinite(am_early) and am_early > 1e-6 else float("nan")

    feat["dqdv_peak_v_shift_100_10"] = pk_v_100 - pk_v_10 if np.isfinite(pk_v_100) and np.isfinite(pk_v_10) else float("nan")
    feat["dqdv_peak_height_ratio_100_10"] = pk_h_100 / pk_h_10 if np.isfinite(pk_h_100) and np.isfinite(pk_h_10) and pk_h_10 > 1e-6 else float("nan")
    feat["dqdv_area_high_ratio_100_10"] = ah_100 / ah_10 if np.isfinite(ah_100) and np.isfinite(ah_10) and ah_10 > 1e-6 else float("nan")
    feat["dqdv_area_mid_ratio_100_10"] = am_100 / am_10 if np.isfinite(am_100) and np.isfinite(am_10) and am_10 > 1e-6 else float("nan")

    # --- Early internal resistance (R0) & thermal / voltage / energy stats ---
    r0_early = _med_col(df_10, "internal_resistance_ohm")
    r0_50 = _med_col(df_around50, "internal_resistance_ohm")
    r0_100 = _med_col(df_around100, "internal_resistance_ohm")

    feat["r0_early_ohm"] = r0_early
    feat["r0_c50_ohm"] = r0_50
    feat["r0_c100_ohm"] = r0_100
    feat["r0_growth_50_5_pct"] = (
        100.0 * (r0_50 - r0_early) / r0_early
        if np.isfinite(r0_50) and np.isfinite(r0_early) and r0_early > 1e-6
        else float("nan")
    )
    feat["r0_growth_100_10_pct"] = (
        100.0 * (r0_100 - r0_early) / r0_early
        if np.isfinite(r0_100) and np.isfinite(r0_early) and r0_early > 1e-6
        else float("nan")
    )

    feat["temp_mean_early_c"] = _med_col(df_50, "temp_mean_c")
    feat["temp_max_early_c"] = float(df_50["temp_max_c"].max()) if not df_50.empty else float("nan")
    feat["v_mean_early_v"] = _med_col(df_10, "v_mean_discharge_v")
    feat["energy_early_wh"] = _med_col(df_10, "discharge_energy_wh")
    feat["ce_mean_early"] = _med_col(df_50, "coulombic_efficiency")

    # Explicit leakage audit columns
    feat["max_cycle_used_50"] = int(df_50["cycle_index"].max()) if not df_50.empty else 0
    feat["max_cycle_used_100"] = int(df_100["cycle_index"].max()) if not df_100.empty else 0
    assert feat["max_cycle_used_50"] <= 55, f"Leakage violation in 50-cycle features: {feat['max_cycle_used_50']}"
    assert feat["max_cycle_used_100"] <= 105, f"Leakage violation in 100-cycle features: {feat['max_cycle_used_100']}"

    return feat


# ---------------------------------------------------------------------------
# NASA PCoE Parser (.mat with Charge + Discharge + EIS Impedance)
# ---------------------------------------------------------------------------
def _parse_nasa_timestamp(time_arr: Any) -> str:
    try:
        arr = np.asarray(time_arr, dtype=float).ravel()
        if arr.size >= 6:
            dt = datetime(
                int(arr[0]), int(arr[1]), int(arr[2]),
                int(arr[3]), int(arr[4]), min(59, int(arr[5])),
            )
            return dt.isoformat()
    except Exception:
        pass
    return ""


def process_nasa_cell(mat_path: Path) -> Dict[str, Any]:
    """Parse a single NASA PCoE .mat file (charge, discharge, and EIS impedance)."""
    mat = sio.loadmat(mat_path, simplify_cells=True)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    raw_cell_id = keys[0]
    cell_id = f"NASA_PCoE__{raw_cell_id}"
    raw_cycles = mat[raw_cell_id]["cycle"]

    chemistry = "LCO"
    form_factor = "18650"
    nominal_cap = 2.0
    dod = 1.0

    # First pass: walk chronologically to pair charge capacities, collect EIS, and collect raw discharges
    eis_records: List[Dict[str, Any]] = []
    raw_discharges: List[Dict[str, Any]] = []
    last_charge_cap = float("nan")
    dchg_counter = 0
    eis_counter = 0

    for pos, cyc in enumerate(raw_cycles):
        ctype = str(cyc.get("type", "")).strip().lower()
        amb_t = float(cyc.get("ambient_temperature", 24.0))
        ts_iso = _parse_nasa_timestamp(cyc.get("time"))
        data = cyc.get("data", {})

        if ctype == "charge":
            t_arr = np.asarray(data.get("Time", []), dtype=float).ravel()
            i_arr = np.asarray(data.get("Current_measured", []), dtype=float).ravel()
            if t_arr.size >= 2 and i_arr.size == t_arr.size:
                m = np.isfinite(t_arr) & np.isfinite(i_arr)
                t_c, i_c = t_arr[m], i_arr[m]
                if t_c.size >= 2:
                    dt = np.diff(t_c)
                    valid_dt = (dt >= 0.0) & (dt < 3600.0)
                    i_mid = 0.5 * (np.maximum(i_c[:-1], 0.0) + np.maximum(i_c[1:], 0.0))
                    q_chg = float(np.sum(i_mid[valid_dt] * dt[valid_dt]) / 3600.0)
                    if q_chg > 0.05:
                        last_charge_cap = q_chg

        elif ctype == "impedance":
            re_raw = data.get("Re", np.nan)
            rct_raw = data.get("Rct", np.nan)
            re_val = float(np.real(re_raw)) if re_raw is not None else float("nan")
            rct_val = float(np.real(rct_raw)) if rct_raw is not None else float("nan")
            r_tot = re_val + rct_val if (np.isfinite(re_val) and np.isfinite(rct_val)) else float("nan")
            r_lo, r_hi = PHYSICAL_BOUNDS["internal_resistance_ohm"]
            if np.isfinite(r_tot) and r_lo <= r_tot <= r_hi and re_val > 0 and rct_val > 0:
                eis_counter += 1
                eis_records.append(
                    {
                        "cell_id": cell_id,
                        "raw_cell_id": raw_cell_id,
                        "source_dataset": "NASA_PCoE",
                        "chemistry": chemistry,
                        "eis_index": eis_counter,
                        "raw_cycle_pos": pos,
                        "preceding_discharge_seq": dchg_counter,
                        "ambient_temp_c": amb_t,
                        "re_ohm": re_val,
                        "rct_ohm": rct_val,
                        "r_total_ohm": r_tot,
                        "timestamp_iso": ts_iso,
                    }
                )

        elif ctype == "discharge":
            dchg_counter += 1
            raw_discharges.append(
                {
                    "raw_cycle_pos": pos,
                    "raw_dchg_seq": dchg_counter,
                    "ambient_temp_c": amb_t,
                    "charge_capacity_ah": last_charge_cap,
                    "data": data,
                }
            )
            last_charge_cap = float("nan")

    # Build EIS interpolation table indexed by raw_cycle_pos
    if eis_records:
        eis_pos = np.array([r["raw_cycle_pos"] for r in eis_records], dtype=float)
        eis_rtot = np.array([r["r_total_ohm"] for r in eis_records], dtype=float)
    else:
        eis_pos = np.array([], dtype=float)
        eis_rtot = np.array([], dtype=float)

    # Extract per-discharge metrics and validate against PHYSICAL_BOUNDS
    dropped_reasons: Dict[str, int] = {}
    parsed_rows: List[Dict[str, Any]] = []
    curve_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _drop(reason: str) -> None:
        dropped_reasons[reason] = dropped_reasons.get(reason, 0) + 1

    for rec in raw_discharges:
        data = rec["data"]
        v_raw = np.asarray(data.get("Voltage_measured", []), dtype=float).ravel()
        i_raw = np.asarray(data.get("Current_measured", []), dtype=float).ravel()
        t_raw = np.asarray(data.get("Time", []), dtype=float).ravel()
        temp_raw = np.asarray(data.get("Temperature_measured", []), dtype=float).ravel()

        n_pts = min(v_raw.size, i_raw.size, t_raw.size)
        if n_pts < 4:
            _drop("too_few_points")
            continue
        v_raw, i_raw, t_raw = v_raw[:n_pts], i_raw[:n_pts], t_raw[:n_pts]

        # Active discharge mask: NASA logs recovery tail after load turns off (I ~ 0)
        active = np.isfinite(v_raw) & np.isfinite(i_raw) & np.isfinite(t_raw) & (i_raw < -0.05)
        if np.sum(active) < 4:
            _drop("no_active_discharge")
            continue

        v_act = v_raw[active]
        i_act = i_raw[active]
        t_act = t_raw[active]

        # Cumulative discharge capacity curve Q(t) [Ah]
        dt = np.diff(t_act, prepend=t_act[0])
        dt = np.where((dt >= 0.0) & (dt < 3600.0), dt, 0.0)
        q_curve = np.cumsum(np.maximum(-i_act, 0.0) * dt) / 3600.0

        # Reported capacity in NASA .mat
        cap_field = data.get("Capacity", np.nan)
        if isinstance(cap_field, np.ndarray):
            cap_val = float(cap_field.ravel()[0]) if cap_field.size > 0 else float("nan")
        else:
            cap_val = float(cap_field) if cap_field is not None else float("nan")

        q_dchg = cap_val if (np.isfinite(cap_val) and cap_val > 1e-4) else float(np.max(q_curve))
        if not np.isfinite(q_dchg) or q_dchg <= 0.05:
            _drop("non_positive_capacity")
            continue

        # Scale q_curve gently if integration slightly differs from NASA Capacity field
        q_curve_max = float(np.max(q_curve))
        if q_curve_max > 1e-6:
            q_curve_scaled = q_curve * (q_dchg / q_curve_max)
        else:
            q_curve_scaled = q_curve

        # dQ/dV & voltage/energy features
        try:
            dqdv_m = extract_dqdv_cycle_metrics(v_act, q_curve_scaled, chemistry=chemistry)
        except Exception:
            _drop("dqdv_extraction_failed")
            continue

        # Full-cycle voltage bounds (v_min from active discharge, v_max from whole discharge record)
        v_min_v = dqdv_m["v_min_v"]
        v_max_v = float(np.nanmax(v_raw[np.isfinite(v_raw)]))
        if not (PHYSICAL_BOUNDS["v_min_v"][0] <= v_min_v <= PHYSICAL_BOUNDS["v_min_v"][1]):
            _drop("v_min_out_of_bounds")
            continue
        if not (PHYSICAL_BOUNDS["v_max_v"][0] <= v_max_v <= PHYSICAL_BOUNDS["v_max_v"][1]):
            _drop("v_max_out_of_bounds")
            continue

        # Temperature during active discharge
        if temp_raw.size >= n_pts:
            t_act_temp = temp_raw[:n_pts][active]
            t_act_temp = t_act_temp[np.isfinite(t_act_temp) & (t_act_temp >= -30.0) & (t_act_temp <= 100.0)]
        else:
            t_act_temp = np.array([], dtype=float)
        if t_act_temp.size > 0:
            temp_mean_c = float(np.mean(t_act_temp))
            temp_max_c = float(np.max(t_act_temp))
            temp_is_measured = True
        else:
            temp_mean_c = rec["ambient_temp_c"]
            temp_max_c = rec["ambient_temp_c"]
            temp_is_measured = False

        # Internal resistance from interpolated NASA EIS (Re + Rct)
        if eis_pos.size > 0:
            r_eis = float(np.interp(rec["raw_cycle_pos"], eis_pos, eis_rtot))
            ir_source = "nasa_eis_re_plus_rct"
        else:
            r_eis, ir_source = estimate_dcir_from_cycle(v_raw, i_raw, t_raw)

        # Coulombic efficiency
        q_chg = rec["charge_capacity_ah"]
        if np.isfinite(q_chg) and q_chg > 0.05:
            ce_raw = q_dchg / q_chg
            ce = float(np.clip(ce_raw, 0.50, 1.15)) if 0.50 <= ce_raw <= 1.25 else float("nan")
        else:
            ce = float("nan")

        parsed_rows.append(
            {
                "raw_cycle_number": rec["raw_dchg_seq"],
                "raw_cycle_pos": rec["raw_cycle_pos"],
                "ambient_temp_c": rec["ambient_temp_c"],
                "discharge_capacity_ah": q_dchg,
                "charge_capacity_ah": q_chg if (np.isfinite(q_chg) and q_chg > 0) else float("nan"),
                "coulombic_efficiency": ce,
                "internal_resistance_ohm": r_eis,
                "ir_source": ir_source,
                "v_min_v": v_min_v,
                "v_max_v": v_max_v,
                "v_mean_discharge_v": dqdv_m["v_mean_discharge_v"],
                "temp_mean_c": temp_mean_c,
                "temp_max_c": temp_max_c,
                "temp_is_measured": temp_is_measured,
                "dqdv_peak_v": dqdv_m["dqdv_peak_v"],
                "dqdv_peak_height": dqdv_m["dqdv_peak_height"],
                "dqdv_area_high_v": dqdv_m["dqdv_area_high_v"],
                "dqdv_area_mid_v": dqdv_m["dqdv_area_mid_v"],
                "discharge_energy_wh": dqdv_m["discharge_energy_wh"],
                "_v_act": v_act,
                "_q_act": q_curve_scaled,
            }
        )

    # Compute robust initial capacity = median of first 3 valid discharge capacities
    q_all = np.array([r["discharge_capacity_ah"] for r in parsed_rows], dtype=float)
    q_init_cands = q_all[q_all > 0.25 * nominal_cap]
    q_init = float(np.median(q_init_cands[: min(3, q_init_cands.size)])) if q_init_cands.size > 0 else float(np.median(q_all[:3]))

    # Enforce SOH physical bounds & build canonical 1-based monotonic cycle_index
    soh_lo, soh_hi = PHYSICAL_BOUNDS["soh"]
    clean_rows: List[Dict[str, Any]] = []
    cyc_idx = 0
    for r in parsed_rows:
        soh = float(r["discharge_capacity_ah"] / q_init)
        if not (soh_lo <= soh <= soh_hi):
            _drop("soh_out_of_bounds")
            continue
        cyc_idx += 1
        v_act = r.pop("_v_act")
        q_act = r.pop("_q_act")
        if cyc_idx <= 110:
            curve_cache[cyc_idx] = (v_act, q_act)
        r["cell_id"] = cell_id
        r["source_dataset"] = "NASA_PCoE"
        r["chemistry"] = chemistry
        r["form_factor"] = form_factor
        r["nominal_capacity_ah"] = nominal_cap
        r["cycle_index"] = cyc_idx
        r["soh"] = soh
        r["dod"] = dod
        clean_rows.append(r)

    df_cell = pd.DataFrame(clean_rows)
    obs_eol80 = detect_robust_eol80(
        df_cell["cycle_index"].to_numpy(int),
        df_cell["soh"].to_numpy(float),
    )

    if obs_eol80 is not None:
        eol80_val = float(obs_eol80)
        is_censored = False
        eol_source = "observed_soh80"
        df_cell["cycle_life_eol80"] = eol80_val
        df_cell["rul_cycles"] = np.maximum(0.0, eol80_val - df_cell["cycle_index"].to_numpy(float))
        df_cell["is_censored"] = False
    else:
        eol80_val = float("nan")
        is_censored = True
        eol_source = "right_censored"
        df_cell["cycle_life_eol80"] = float("nan")
        df_cell["rul_cycles"] = float("nan")
        df_cell["is_censored"] = True

    # Link NASA EIS records to nearest clean discharge cycle & interpolated SOH
    if eis_records and not df_cell.empty:
        d_pos = df_cell["raw_cycle_pos"].to_numpy(float)
        d_cidx = df_cell["cycle_index"].to_numpy(float)
        d_soh = df_cell["soh"].to_numpy(float)
        for er in eis_records:
            p_val = float(er["raw_cycle_pos"])
            er["nearest_discharge_cycle"] = int(round(float(np.interp(p_val, d_pos, d_cidx))))
            er["soh_interp"] = float(np.interp(p_val, d_pos, d_soh))

    df_cell = df_cell.drop(columns=["raw_cycle_pos"])

    cell_meta = _summarize_cell(
        cell_id=cell_id,
        raw_cell_id=raw_cell_id,
        source_dataset="NASA_PCoE",
        chemistry=chemistry,
        form_factor=form_factor,
        nominal_capacity_ah=nominal_cap,
        initial_capacity_ah=q_init,
        ambient_temp_c=float(df_cell["ambient_temp_c"].median()),
        dod=dod,
        n_raw_cycles=len(raw_discharges),
        df_cell=df_cell,
        obs_eol80=obs_eol80,
        official_life_label=float("nan"),
        cycle_life_eol80=eol80_val,
        is_censored=is_censored,
        eol_source=eol_source,
        dropped_reasons=dropped_reasons,
    )
    early_feat = build_early_life_features_for_cell(cell_meta, df_cell, curve_cache)

    return {
        "cycles_df": df_cell,
        "cell_summary": cell_meta,
        "early_features": early_feat,
        "eis_records": eis_records,
        "dropped_reasons": dropped_reasons,
    }


# ---------------------------------------------------------------------------
# BatteryLife (.pkl) Metadata Helpers & Worker
# ---------------------------------------------------------------------------
def _normalize_chemistry(source_dataset: str, cathode: Optional[str], filename: str) -> str:
    c = (cathode or "").upper()
    fn = filename.upper()
    if source_dataset == "HNEI" or ("NMC" in fn and "LCO" in fn) or ("LICOO2" in c and "LINI" in c):
        return "NMC_LCO"
    if "LFP" in c or "LIFEPO4" in c or "_LFP_" in fn:
        return "LFP"
    if "NCA" in c or "AL0.05" in c or "_NCA_" in fn:
        return "NCA"
    if "NMC" in c or "_NMC_" in fn:
        return "NMC"
    if "LCO" in c or "LICOO2" in c or source_dataset == "CALCE":
        return "LCO"
    raise ValueError(f"Unknown chemistry for {source_dataset} / {filename}: cathode={cathode}")


def _normalize_form_factor(raw_ff: Optional[str], source_dataset: str) -> str:
    s = (raw_ff or "").lower()
    if "18650" in s or source_dataset in ("HNEI", "SNL", "UL_PUR", "NASA_PCoE"):
        return "18650"
    if "prismatic" in s or source_dataset in ("CALB", "CALCE"):
        return "prismatic"
    if "pouch" in s:
        return "pouch"
    if "21700" in s:
        return "21700"
    return s or "18650"


def _parse_ambient_temp(source_dataset: str, filename: str, obj: Dict[str, Any]) -> float:
    if source_dataset == "CALB":
        # CALB_{temp}_{id}.pkl -> e.g., CALB_0_B182.pkl, CALB_25_T25-1.pkl
        m = re.match(r"CALB_(\d+)_", filename)
        if m:
            return float(m.group(1))
    if source_dataset == "CALCE":
        return 25.0
    if source_dataset == "HNEI":
        m = re.search(r"_(\d+)C_", filename)
        return float(m.group(1)) if m else 25.0
    if source_dataset == "SNL":
        m = re.search(r"_(\d+)C_", filename)
        if m:
            return float(m.group(1))
    if source_dataset == "UL_PUR":
        m = re.search(r"_(\d+)C_", filename)
        return float(m.group(1)) if m else 23.0
    return 25.0


def process_batterylife_cell(args: Tuple[str, str, Optional[int]]) -> Dict[str, Any]:
    """Worker to parse a single BatteryLife .pkl cell file cleanly."""
    source_dataset, pkl_path_str, official_label = args
    pkl_path = Path(pkl_path_str)
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)

    raw_cell_id = str(obj.get("cell_id") or pkl_path.stem)
    cell_id = f"{source_dataset}__{raw_cell_id}"
    chemistry = _normalize_chemistry(source_dataset, obj.get("cathode_material"), pkl_path.name)
    form_factor = _normalize_form_factor(obj.get("form_factor"), source_dataset)
    nominal_cap = float(obj.get("nominal_capacity_in_Ah"))
    ambient_temp_c = _parse_ambient_temp(source_dataset, pkl_path.name, obj)

    soc_int = obj.get("SOC_interval")
    if isinstance(soc_int, (list, tuple)) and len(soc_int) == 2:
        dod = float(max(0.05, min(1.0, float(soc_int[1]) - float(soc_int[0]))))
    else:
        dod = 1.0

    raw_cycles = obj.get("cycle_data", [])
    dropped_reasons: Dict[str, int] = {}

    def _drop(reason: str) -> None:
        dropped_reasons[reason] = dropped_reasons.get(reason, 0) + 1

    # Pass 1: Extract raw cycle summaries and discharge curves
    parsed_rows: List[Dict[str, Any]] = []
    temp_curves_by_raw_idx: List[Tuple[np.ndarray, np.ndarray]] = []

    for raw_pos, cyc in enumerate(raw_cycles):
        raw_cnum = int(cyc.get("cycle_number", raw_pos + 1))
        v_raw = np.asarray(cyc.get("voltage_in_V", []), dtype=float).ravel()
        i_raw = np.asarray(cyc.get("current_in_A", []), dtype=float).ravel()
        qd_raw = np.asarray(cyc.get("discharge_capacity_in_Ah", []), dtype=float).ravel()
        qc_raw = np.asarray(cyc.get("charge_capacity_in_Ah", []), dtype=float).ravel()
        t_raw = np.asarray(cyc.get("time_in_s", []), dtype=float).ravel() if cyc.get("time_in_s") is not None else None
        temp_raw_obj = cyc.get("temperature_in_C")
        temp_raw = np.asarray(temp_raw_obj, dtype=float).ravel() if temp_raw_obj is not None and len(temp_raw_obj) > 0 else None

        n_pts = min(v_raw.size, i_raw.size, qd_raw.size)
        if n_pts < 2:
            _drop("too_few_points")
            continue
        v_raw, i_raw, qd_raw = v_raw[:n_pts], i_raw[:n_pts], qd_raw[:n_pts]

        # Active discharge mask (negative current)
        dchg_mask = np.isfinite(v_raw) & np.isfinite(i_raw) & np.isfinite(qd_raw) & (i_raw < -1e-4)
        if np.sum(dchg_mask) < 2:
            _drop("no_active_discharge")
            continue

        v_d = v_raw[dchg_mask]
        q_d = qd_raw[dchg_mask]
        q_dchg = float(np.nanmax(q_d))
        if not np.isfinite(q_dchg) or q_dchg <= 1e-4:
            # Fallback to max over full cycle if Qd resets at end of discharge
            q_dchg = float(np.nanmax(qd_raw[np.isfinite(qd_raw)])) if np.any(np.isfinite(qd_raw)) else 0.0
        if not np.isfinite(q_dchg) or q_dchg <= 1e-4:
            _drop("non_positive_capacity")
            continue

        # Ensure discharge Q curve spans [0, q_dchg] monotonically
        q_d_span = float(np.nanmax(q_d) - np.nanmin(q_d))
        if q_d_span < 0.05 * q_dchg and t_raw is not None and t_raw.size >= n_pts:
            # Re-integrate from current if Qd array is constant/stepped
            t_d = t_raw[:n_pts][dchg_mask]
            i_d = i_raw[dchg_mask]
            dt_d = np.diff(t_d, prepend=t_d[0])
            dt_d = np.where((dt_d >= 0.0) & (dt_d < 3600.0), dt_d, 0.0)
            q_d_use = np.cumsum(np.maximum(-i_d, 0.0) * dt_d) / 3600.0
            if float(np.max(q_d_use)) > 1e-6:
                q_d_use = q_d_use * (q_dchg / float(np.max(q_d_use)))
        else:
            q_d_use = q_d - q_d[0]

        try:
            dqdv_m = extract_dqdv_cycle_metrics(v_d, q_d_use, chemistry=chemistry)
        except Exception:
            _drop("dqdv_extraction_failed")
            continue

        v_min_v = dqdv_m["v_min_v"]
        v_max_v = float(np.nanmax(v_raw[np.isfinite(v_raw)]))
        if not (PHYSICAL_BOUNDS["v_min_v"][0] <= v_min_v <= PHYSICAL_BOUNDS["v_min_v"][1]):
            _drop("v_min_out_of_bounds")
            continue
        if not (PHYSICAL_BOUNDS["v_max_v"][0] <= v_max_v <= PHYSICAL_BOUNDS["v_max_v"][1]):
            _drop("v_max_out_of_bounds")
            continue

        # Charge capacity & Coulombic efficiency
        if qc_raw.size > 0 and np.any(np.isfinite(qc_raw)):
            q_chg = float(np.nanmax(qc_raw[np.isfinite(qc_raw)]))
            if q_chg <= 1e-4:
                q_chg = float("nan")
        else:
            q_chg = float("nan")

        if np.isfinite(q_chg) and q_chg > 1e-4:
            ce_raw = q_dchg / q_chg
            ce = float(np.clip(ce_raw, 0.50, 1.15)) if 0.50 <= ce_raw <= 1.25 else float("nan")
        else:
            ce = float("nan")

        # Temperature during discharge
        temp_is_measured = False
        temp_mean_c = ambient_temp_c
        temp_max_c = ambient_temp_c
        if temp_raw is not None and temp_raw.size >= n_pts:
            t_d_temp = temp_raw[:n_pts][dchg_mask]
            t_d_temp = t_d_temp[np.isfinite(t_d_temp) & (t_d_temp >= -30.0) & (t_d_temp <= 100.0)]
            if t_d_temp.size > 0:
                temp_mean_c = float(np.mean(t_d_temp))
                temp_max_c = float(np.max(t_d_temp))
                temp_is_measured = True

        # Internal resistance: prefer provided field if present & valid, else DCIR from current steps
        ir_raw = cyc.get("internal_resistance_in_ohm")
        r_lo, r_hi = PHYSICAL_BOUNDS["internal_resistance_ohm"]
        if ir_raw is not None and np.isfinite(float(ir_raw)) and r_lo <= float(ir_raw) <= r_hi:
            ir_val = float(ir_raw)
            ir_source = "reported_ir"
        else:
            ir_val, ir_source = estimate_dcir_from_cycle(v_raw, i_raw, t_raw)

        parsed_rows.append(
            {
                "raw_cycle_number": raw_cnum,
                "ambient_temp_c": ambient_temp_c,
                "discharge_capacity_ah": q_dchg,
                "charge_capacity_ah": q_chg,
                "coulombic_efficiency": ce,
                "internal_resistance_ohm": ir_val,
                "ir_source": ir_source,
                "v_min_v": v_min_v,
                "v_max_v": v_max_v,
                "v_mean_discharge_v": dqdv_m["v_mean_discharge_v"],
                "temp_mean_c": temp_mean_c,
                "temp_max_c": temp_max_c,
                "temp_is_measured": temp_is_measured,
                "dqdv_peak_v": dqdv_m["dqdv_peak_v"],
                "dqdv_peak_height": dqdv_m["dqdv_peak_height"],
                "dqdv_area_high_v": dqdv_m["dqdv_area_high_v"],
                "dqdv_area_mid_v": dqdv_m["dqdv_area_mid_v"],
                "discharge_energy_wh": dqdv_m["discharge_energy_wh"],
                "_curve_slot": len(temp_curves_by_raw_idx),
            }
        )
        # Only retain raw (V, Q) curves for early cycles (<= 130 raw cycles) to keep memory tiny
        if len(parsed_rows) <= 130:
            temp_curves_by_raw_idx.append((v_d.astype(np.float32), q_d_use.astype(np.float32)))
        else:
            temp_curves_by_raw_idx.append((np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)))

    if not parsed_rows:
        raise RuntimeError(f"Zero valid discharge cycles parsed for {cell_id}!")

    # Compute robust initial capacity = median of first 3 valid cycles > 25% nominal*dod
    q_all = np.array([r["discharge_capacity_ah"] for r in parsed_rows], dtype=float)
    q_thresh = 0.25 * nominal_cap * dod
    q_init_cands = q_all[q_all > q_thresh]
    if q_init_cands.size >= 1:
        q_init = float(np.median(q_init_cands[: min(3, q_init_cands.size)]))
    else:
        q_init = float(np.median(q_all[: min(3, q_all.size)]))

    # Enforce SOH physical bounds & build 1-based monotonic cycle_index
    soh_lo, soh_hi = PHYSICAL_BOUNDS["soh"]
    clean_rows: List[Dict[str, Any]] = []
    early_curves: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    cyc_idx = 0

    for r in parsed_rows:
        slot = r.pop("_curve_slot")
        soh = float(r["discharge_capacity_ah"] / q_init)
        if not (soh_lo <= soh <= soh_hi):
            _drop("soh_out_of_bounds")
            continue
        cyc_idx += 1
        if cyc_idx <= 110 and temp_curves_by_raw_idx[slot][0].size >= 4:
            early_curves[cyc_idx] = (
                temp_curves_by_raw_idx[slot][0].astype(float),
                temp_curves_by_raw_idx[slot][1].astype(float),
            )
        r["cell_id"] = cell_id
        r["source_dataset"] = source_dataset
        r["chemistry"] = chemistry
        r["form_factor"] = form_factor
        r["nominal_capacity_ah"] = nominal_cap
        r["cycle_index"] = cyc_idx
        r["soh"] = soh
        r["dod"] = dod
        clean_rows.append(r)

    df_cell = pd.DataFrame(clean_rows)
    obs_eol80 = detect_robust_eol80(
        df_cell["cycle_index"].to_numpy(int),
        df_cell["soh"].to_numpy(float),
    )

    off_lbl_val = float(official_label) if official_label is not None else float("nan")

    # Canonical EOL80 assignment:
    # - For CALB, BatteryLife .pkl files are intentionally truncated at cycle 100 while
    #   CALB_labels.json holds the true full-test industrial cycle life (90% SOH benchmark).
    # - For all other labs (CALCE, HNEI, SNL, UL_PUR), full trajectories are present:
    #   prefer robust observed SOH <= 0.80 when reached; otherwise right-censored.
    if source_dataset == "CALB" and np.isfinite(off_lbl_val):
        eol80_val = off_lbl_val
        is_censored = False
        eol_source = "calb_official_batterylife_label_90pct"
    elif obs_eol80 is not None:
        eol80_val = float(obs_eol80)
        is_censored = False
        eol_source = "observed_soh80"
    else:
        eol80_val = float("nan")
        is_censored = True
        eol_source = "right_censored"

    if not is_censored and np.isfinite(eol80_val):
        df_cell["cycle_life_eol80"] = eol80_val
        df_cell["rul_cycles"] = np.maximum(0.0, eol80_val - df_cell["cycle_index"].to_numpy(float))
        df_cell["is_censored"] = False
    else:
        df_cell["cycle_life_eol80"] = float("nan")
        df_cell["rul_cycles"] = float("nan")
        df_cell["is_censored"] = True

    cell_meta = _summarize_cell(
        cell_id=cell_id,
        raw_cell_id=raw_cell_id,
        source_dataset=source_dataset,
        chemistry=chemistry,
        form_factor=form_factor,
        nominal_capacity_ah=nominal_cap,
        initial_capacity_ah=q_init,
        ambient_temp_c=ambient_temp_c,
        dod=dod,
        n_raw_cycles=len(raw_cycles),
        df_cell=df_cell,
        obs_eol80=obs_eol80,
        official_life_label=off_lbl_val,
        cycle_life_eol80=eol80_val,
        is_censored=is_censored,
        eol_source=eol_source,
        dropped_reasons=dropped_reasons,
    )
    early_feat = build_early_life_features_for_cell(cell_meta, df_cell, early_curves)

    return {
        "cycles_df": df_cell,
        "cell_summary": cell_meta,
        "early_features": early_feat,
        "dropped_reasons": dropped_reasons,
    }


def _summarize_cell(
    *,
    cell_id: str,
    raw_cell_id: str,
    source_dataset: str,
    chemistry: str,
    form_factor: str,
    nominal_capacity_ah: float,
    initial_capacity_ah: float,
    ambient_temp_c: float,
    dod: float,
    n_raw_cycles: int,
    df_cell: pd.DataFrame,
    obs_eol80: Optional[int],
    official_life_label: float,
    cycle_life_eol80: float,
    is_censored: bool,
    eol_source: str,
    dropped_reasons: Dict[str, int],
) -> Dict[str, Any]:
    n_valid = int(len(df_cell))
    n_dropped = int(sum(dropped_reasons.values()))
    early_sl = df_cell.iloc[: min(5, n_valid)]
    late_sl = df_cell.iloc[max(0, n_valid - 5) :]

    ir_valid = df_cell["internal_resistance_ohm"].dropna()
    ce_valid = df_cell["coulombic_efficiency"].dropna()

    return {
        "cell_id": cell_id,
        "raw_cell_id": raw_cell_id,
        "source_dataset": source_dataset,
        "chemistry": chemistry,
        "form_factor": form_factor,
        "nominal_capacity_ah": round(nominal_capacity_ah, 4),
        "initial_capacity_ah": round(initial_capacity_ah, 5),
        "ambient_temp_c": round(ambient_temp_c, 2),
        "dod": round(dod, 3),
        "n_raw_cycles": n_raw_cycles,
        "n_valid_cycles": n_valid,
        "n_dropped_cycles": n_dropped,
        "soh_initial": round(float(df_cell["soh"].iloc[0]), 5),
        "soh_min": round(float(df_cell["soh"].min()), 5),
        "soh_final": round(float(df_cell["soh"].iloc[-1]), 5),
        "observed_eol80_cycle": float(obs_eol80) if obs_eol80 is not None else float("nan"),
        "official_life_label": official_life_label,
        "cycle_life_eol80": cycle_life_eol80,
        "is_censored": bool(is_censored),
        "eol_source": eol_source,
        "temp_is_measured": bool(df_cell["temp_is_measured"].any()),
        "temp_mean_overall_c": round(float(df_cell["temp_mean_c"].mean()), 3),
        "temp_max_overall_c": round(float(df_cell["temp_max_c"].max()), 3),
        "ir_coverage_pct": round(100.0 * len(ir_valid) / max(1, n_valid), 2),
        "ir_early_ohm": round(float(early_sl["internal_resistance_ohm"].median()), 6)
        if early_sl["internal_resistance_ohm"].notna().any()
        else float("nan"),
        "ir_late_ohm": round(float(late_sl["internal_resistance_ohm"].median()), 6)
        if late_sl["internal_resistance_ohm"].notna().any()
        else float("nan"),
        "dqdv_peak_v_early": round(float(early_sl["dqdv_peak_v"].median()), 5),
        "dqdv_peak_v_late": round(float(late_sl["dqdv_peak_v"].median()), 5),
        "dqdv_peak_height_early": round(float(early_sl["dqdv_peak_height"].median()), 5),
        "dqdv_peak_height_late": round(float(late_sl["dqdv_peak_height"].median()), 5),
        "ce_median": round(float(ce_valid.median()), 5) if len(ce_valid) > 0 else float("nan"),
    }


# ---------------------------------------------------------------------------
# Publication-Grade 4-Panel Lakehouse Overview Figure
# ---------------------------------------------------------------------------
def generate_overview_figure(
    cycles_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    nasa_eis_df: pd.DataFrame,
    nasa_dir: Path,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Segoe UI", "Calibri"],
            "axes.unicode_minus": False,
            "text.parse_math": False,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
    log_fmt = FuncFormatter(lambda x, _: f"{int(round(x)):,}" if x >= 1 else f"{x:g}")
    empty_fmt = FuncFormatter(lambda x, _: "")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=300)
    fig.patch.set_facecolor("white")

    # ---------------- Panel A: Multi-Chemistry SOH Trajectories ----------------
    ax = axes[0, 0]
    chem_order = ["LCO", "NMC", "NCA", "NMC_LCO", "LFP"]
    for chem in chem_order:
        sub_cells = cells_df[cells_df["chemistry"] == chem]["cell_id"].tolist()
        col = CHEMISTRY_COLORS.get(chem, "#333333")
        for cid in sub_cells:
            cdf = cycles_df[cycles_df["cell_id"] == cid]
            # Smooth sub-sampling only for plotting dense 4000-cycle SNL lines cleanly
            step = max(1, len(cdf) // 250)
            ax.plot(
                cdf["cycle_index"].iloc[::step],
                cdf["soh"].iloc[::step],
                color=col,
                alpha=0.45 if len(sub_cells) > 15 else 0.72,
                linewidth=1.1,
            )

    ax.axhline(0.80, color="#222222", linestyle="--", linewidth=1.3, label="80% EOL Threshold")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(log_fmt)
    ax.xaxis.set_minor_formatter(empty_fmt)
    ax.set_xlim(1, max(5000, int(cycles_df["cycle_index"].max() * 1.1)))
    ax.set_ylim(0.45, 1.08)
    ax.set_xlabel("Cycle Index (log scale)")
    ax.set_ylabel("State of Health (SOH = Q / Q0)")
    ax.set_title("A. Real Multi-Chemistry SOH Degradation (133 Cells, 6 Labs)")

    legend_handles = []
    for chem in chem_order:
        cnt = int((cells_df["chemistry"] == chem).sum())
        if cnt > 0:
            legend_handles.append(
                Line2D([0], [0], color=CHEMISTRY_COLORS[chem], lw=2.2, label=f"{chem} (n={cnt})")
            )
    legend_handles.append(Line2D([0], [0], color="#222222", lw=1.3, ls="--", label="EOL 80%"))
    ax.legend(handles=legend_handles, loc="lower left", frameon=True, framealpha=0.9, fontsize=8.8)

    # ---------------- Panel B: EOL80 Distribution by Chemistry ----------------
    ax = axes[0, 1]
    labeled = cells_df[~cells_df["is_censored"] & cells_df["cycle_life_eol80"].notna()].copy()
    present_chems = [c for c in chem_order if (labeled["chemistry"] == c).any()]
    data_groups = [labeled[labeled["chemistry"] == c]["cycle_life_eol80"].to_numpy(float) for c in present_chems]

    bp = ax.boxplot(
        data_groups,
        positions=np.arange(len(present_chems)),
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.8),
        whiskerprops=dict(color="#444444", linewidth=1.2),
        capprops=dict(color="#444444", linewidth=1.2),
    )
    rng = np.random.default_rng(42)
    for idx, (patch, chem, vals) in enumerate(zip(bp["boxes"], present_chems, data_groups)):
        col = CHEMISTRY_COLORS[chem]
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.5)
        jitter = rng.normal(0.0, 0.08, size=len(vals))
        ax.scatter(
            np.full_like(vals, idx, dtype=float) + jitter,
            vals,
            color=col,
            edgecolors="white",
            linewidths=0.4,
            s=28,
            alpha=0.85,
            zorder=4,
        )
        med = float(np.median(vals))
        ax.text(
            idx,
            float(np.max(vals)) * 1.15,
            f"n={len(vals)}\nmed={int(round(med))}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#222222",
        )

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(log_fmt)
    ax.yaxis.set_minor_formatter(empty_fmt)
    ax.set_xticks(np.arange(len(present_chems)))
    ax.set_xticklabels(present_chems)
    ax.set_ylim(40, float(labeled["cycle_life_eol80"].max()) * 2.4)
    ax.set_ylabel("Cycle Life to EOL (cycles, log scale)")
    ax.set_title("B. Ground-Truth Cycle Life Distribution by Chemistry")

    # ---------------- Panel C: Real NASA EIS (Re + Rct) vs SOH ----------------
    ax = axes[1, 0]
    nasa_main = ["NASA_PCoE__B0005", "NASA_PCoE__B0006", "NASA_PCoE__B0007", "NASA_PCoE__B0018"]
    nasa_palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    for cid, col in zip(nasa_main, nasa_palette):
        sub_eis = nasa_eis_df[nasa_eis_df["cell_id"] == cid].dropna(subset=["soh_interp", "r_total_ohm"])
        if sub_eis.empty:
            continue
        label_short = cid.split("__")[1]
        ax.scatter(
            sub_eis["soh_interp"] * 100.0,
            sub_eis["r_total_ohm"] * 1000.0,
            s=18,
            alpha=0.68,
            color=col,
            label=f"{label_short} (Re+Rct)",
        )
        # Smooth monotonic trend line
        order = np.argsort(sub_eis["soh_interp"].to_numpy(float))
        x_s = sub_eis["soh_interp"].to_numpy(float)[order] * 100.0
        y_s = sub_eis["r_total_ohm"].to_numpy(float)[order] * 1000.0
        if x_s.size >= 10:
            z = np.polyfit(x_s, y_s, deg=2)
            x_fit = np.linspace(x_s.min(), x_s.max(), 80)
            ax.plot(x_fit, np.polyval(z, x_fit), color=col, linewidth=1.6, alpha=0.9)

    ax.invert_xaxis()
    ax.axvline(80.0, color="#222222", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.set_xlabel("State of Health [%] (degrading left -> right)")
    ax.set_ylabel("Total EIS Impedance Re + Rct [mOhm]")
    ax.set_title("C. Real NASA PCoE EIS Impedance Growth vs. SOH")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8.8)

    # ---------------- Panel D: Real dQ/dV Peak Evolution (NASA B0005) ----------------
    ax = axes[1, 1]
    b0005_mat = sio.loadmat(nasa_dir / "B0005.mat", simplify_cells=True)["B0005"]["cycle"]
    dchg_list = [c for c in b0005_mat if str(c["type"]).strip().lower() == "discharge"]
    chosen_cycles = [5, 45, 95, 135, 165]
    cmap_vals = ["#08519c", "#3182bd", "#6baed6", "#fd8d3c", "#bd0026"]

    for c_idx_1b, col in zip(chosen_cycles, cmap_vals):
        if c_idx_1b > len(dchg_list):
            continue
        data = dchg_list[c_idx_1b - 1]["data"]
        v_r = np.asarray(data["Voltage_measured"], dtype=float).ravel()
        i_r = np.asarray(data["Current_measured"], dtype=float).ravel()
        t_r = np.asarray(data["Time"], dtype=float).ravel()
        act = np.isfinite(v_r) & np.isfinite(i_r) & np.isfinite(t_r) & (i_r < -0.05)
        v_a, i_a, t_a = v_r[act], i_r[act], t_r[act]
        dt = np.diff(t_a, prepend=t_a[0])
        dt = np.where((dt >= 0.0) & (dt < 3600.0), dt, 0.0)
        q_a = np.cumsum(np.maximum(-i_a, 0.0) * dt) / 3600.0
        cap = float(data["Capacity"])
        q_a = q_a * (cap / max(float(np.max(q_a)), 1e-6))

        order = np.argsort(v_a)
        v_s, q_s = v_a[order], q_a[order]
        v_u, inv = np.unique(np.round(v_s, 4), return_inverse=True)
        q_u = np.bincount(inv, weights=q_s) / np.bincount(inv)
        v_grid = np.linspace(max(2.9, float(v_u[0])), min(4.05, float(v_u[-1])), 180)
        q_grid = np.interp(v_grid, v_u, q_u)
        dv = float(v_grid[1] - v_grid[0])
        dqdv = np.abs(savgol_filter(q_grid, window_length=19, polyorder=3, deriv=1, delta=dv))
        dqdv = np.maximum(0.0, savgol_filter(dqdv, window_length=11, polyorder=2))

        soh_pct = 100.0 * cap / float(dchg_list[0]["data"]["Capacity"])
        ax.plot(v_grid, dqdv, color=col, linewidth=2.0, label=f"Cyc {c_idx_1b:3d} (SOH {soh_pct:.1f}%)")

    ax.set_xlim(3.0, 4.05)
    ax.set_xlabel("Terminal Discharge Voltage [V]")
    ax.set_ylabel("|dQ/dV|  [Ah / V]")
    ax.set_title("D. Real ICA (dQ/dV) Peak Shift & Attenuation (NASA B0005)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8.8)

    fig.suptitle(
        "DCTG Multi-Chemistry Battery Data Lakehouse — 6 Labs, 5 Chemistries, 133 Real Cells",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main End-to-End Orchestrator
# ---------------------------------------------------------------------------
def run_consolidation(
    raw_root: Path = PROJECT_ROOT / "data" / "raw",
    out_dir: Path = PROJECT_ROOT / "data" / "consolidated",
    fig_path: Path = PROJECT_ROOT / "artifacts" / "figures" / "lakehouse_multichem_overview.png",
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    nasa_dir = raw_root / "nasa"
    bl_dir = raw_root / "batterylife_extracted"
    labels_dir = bl_dir / "Life labels"

    # Load official BatteryLife labels
    label_files = {
        "CALB": labels_dir / "CALB_labels.json",
        "CALCE": labels_dir / "CALCE_labels.json",
        "HNEI": labels_dir / "HNEI_labels.json",
        "SNL": labels_dir / "SNL_labels.json",
        "UL_PUR": labels_dir / "UL-PUR_labels.json",
    }
    official_labels: Dict[str, Dict[str, int]] = {}
    for ds, lp in label_files.items():
        if lp.exists():
            official_labels[ds] = json.loads(lp.read_text(encoding="utf-8"))
        else:
            official_labels[ds] = {}

    all_cycle_dfs: List[pd.DataFrame] = []
    all_cell_summaries: List[Dict[str, Any]] = []
    all_early_features: List[Dict[str, Any]] = []
    all_nasa_eis: List[Dict[str, Any]] = []
    dropped_by_dataset: Dict[str, Dict[str, int]] = {}

    # 1. Process NASA PCoE (.mat)
    nasa_files = sorted(nasa_dir.glob("*.mat"))
    print(f"[1/3] Consolidating {len(nasa_files)} NASA PCoE .mat cells (with EIS)...")
    for mp in nasa_files:
        res = process_nasa_cell(mp)
        all_cycle_dfs.append(res["cycles_df"])
        all_cell_summaries.append(res["cell_summary"])
        all_early_features.append(res["early_features"])
        all_nasa_eis.extend(res["eis_records"])
        ds_drops = dropped_by_dataset.setdefault("NASA_PCoE", {})
        for k, v in res["dropped_reasons"].items():
            ds_drops[k] = ds_drops.get(k, 0) + v

    # 2. Process BatteryLife datasets in parallel across CPU cores
    bl_datasets = ["CALB", "CALCE", "HNEI", "SNL", "UL_PUR"]
    jobs: List[Tuple[str, str, Optional[int]]] = []
    for ds in bl_datasets:
        for pkl_p in sorted((bl_dir / ds).glob("*.pkl")):
            lbl = official_labels.get(ds, {}).get(pkl_p.name)
            jobs.append((ds, str(pkl_p), lbl))

    n_workers = max_workers or min(8, max(1, (os.cpu_count() or 4) - 2))
    print(f"[2/3] Consolidating {len(jobs)} BatteryLife .pkl cells across {n_workers} workers...")

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(process_batterylife_cell, job): job for job in jobs}
        done_cnt = 0
        for fut in as_completed(futures):
            ds, pkl_str, _ = futures[fut]
            res = fut.result()
            all_cycle_dfs.append(res["cycles_df"])
            all_cell_summaries.append(res["cell_summary"])
            all_early_features.append(res["early_features"])
            ds_drops = dropped_by_dataset.setdefault(ds, {})
            for k, v in res["dropped_reasons"].items():
                ds_drops[k] = ds_drops.get(k, 0) + v
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(jobs):
                print(f"      Processed {done_cnt}/{len(jobs)} BatteryLife cells ({time.perf_counter() - t_start:.1f}s)")

    # 3. Assemble canonical deterministic tables
    print("[3/3] Assembling canonical Parquet Lakehouse & validating physical invariants...")
    cycles_df = pd.concat(all_cycle_dfs, ignore_index=True)
    cycles_df = cycles_df.sort_values(["cell_id", "cycle_index"], kind="mergesort").reset_index(drop=True)

    # Order columns: CYCLE_REQUIRED_COLUMNS first, followed by provenance columns
    extra_cols = [c for c in cycles_df.columns if c not in CYCLE_REQUIRED_COLUMNS]
    missing_req = [c for c in CYCLE_REQUIRED_COLUMNS if c not in cycles_df.columns]
    assert not missing_req, f"Missing required schema columns: {missing_req}"
    cycles_df = cycles_df[CYCLE_REQUIRED_COLUMNS + extra_cols]

    # Enforce strict dtypes
    cycles_df["cycle_index"] = cycles_df["cycle_index"].astype("int32")
    cycles_df["is_censored"] = cycles_df["is_censored"].astype(bool)
    cycles_df["temp_is_measured"] = cycles_df["temp_is_measured"].astype(bool)

    cells_df = pd.DataFrame(all_cell_summaries).sort_values(["source_dataset", "cell_id"]).reset_index(drop=True)
    early_df = pd.DataFrame(all_early_features).sort_values(["source_dataset", "cell_id"]).reset_index(drop=True)
    nasa_eis_df = pd.DataFrame(all_nasa_eis).sort_values(["cell_id", "eis_index"]).reset_index(drop=True)

    # ---------------- Strict Validation & Schema Audit ----------------
    # Core columns that MUST have ZERO NaNs
    core_zero_nan_cols = [
        "cell_id",
        "source_dataset",
        "chemistry",
        "form_factor",
        "nominal_capacity_ah",
        "ambient_temp_c",
        "cycle_index",
        "discharge_capacity_ah",
        "soh",
        "v_min_v",
        "v_max_v",
        "v_mean_discharge_v",
        "temp_mean_c",
        "temp_max_c",
        "dqdv_peak_v",
        "dqdv_peak_height",
        "dqdv_area_high_v",
        "dqdv_area_mid_v",
        "discharge_energy_wh",
        "is_censored",
    ]
    core_nan_counts = {c: int(cycles_df[c].isna().sum()) for c in core_zero_nan_cols}
    non_zero_core_nans = {c: n for c, n in core_nan_counts.items() if n > 0}
    assert not non_zero_core_nans, f"NaNs found in required core columns: {non_zero_core_nans}"

    # Physical bounds check across every bounded column (non-null entries)
    bounds_audit: Dict[str, Dict[str, Any]] = {}
    all_bounds_ok = True
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        s = cycles_df[col].dropna()
        n_viol = int(((s < lo) | (s > hi)).sum())
        if n_viol > 0:
            all_bounds_ok = False
        bounds_audit[col] = {
            "bound_min": lo,
            "bound_max": hi,
            "observed_min": round(float(s.min()), 6) if len(s) else None,
            "observed_max": round(float(s.max()), 6) if len(s) else None,
            "n_non_null": int(len(s)),
            "n_violations": n_viol,
            "passed": n_viol == 0,
        }
    assert all_bounds_ok, f"Physical bound violations detected: {bounds_audit}"

    # Check monotonic 1-based cycle_index per cell & non-negative RUL
    non_mono_cells = []
    for cid, grp in cycles_df.groupby("cell_id", sort=False):
        ci = grp["cycle_index"].to_numpy()
        if not np.array_equal(ci, np.arange(1, len(ci) + 1)):
            non_mono_cells.append(cid)
    assert not non_mono_cells, f"Non-monotonic cycle indices in cells: {non_mono_cells[:5]}"

    rul_non_null = cycles_df["rul_cycles"].dropna()
    assert bool((rul_non_null >= 0.0).all()), "Negative RUL detected!"

    # Zero-leakage check on early_life_features
    assert int(early_df["max_cycle_used_50"].max()) <= 55
    assert int(early_df["max_cycle_used_100"].max()) <= 105

    # Save Parquet outputs
    cycles_path = out_dir / "cycles.parquet"
    cells_path = out_dir / "cells_summary.parquet"
    early_path = out_dir / "early_life_features.parquet"
    eis_path = out_dir / "nasa_eis.parquet"
    report_path = out_dir / "consolidation_report.json"

    cycles_df.to_parquet(cycles_path, index=False, compression="snappy")
    cells_df.to_parquet(cells_path, index=False, compression="snappy")
    early_df.to_parquet(early_path, index=False, compression="snappy")
    nasa_eis_df.to_parquet(eis_path, index=False, compression="snappy")

    # Build comprehensive consolidation_report.json
    by_source = {}
    for ds, grp in cells_df.groupby("source_dataset"):
        ds_cyc = cycles_df[cycles_df["source_dataset"] == ds]
        eol_s = grp.loc[~grp["is_censored"], "cycle_life_eol80"].dropna()
        by_source[str(ds)] = {
            "n_cells": int(len(grp)),
            "n_raw_cycles": int(grp["n_raw_cycles"].sum()),
            "n_valid_cycles": int(len(ds_cyc)),
            "n_dropped_cycles": int(grp["n_dropped_cycles"].sum()),
            "dropped_reasons": dropped_by_dataset.get(str(ds), {}),
            "chemistries": grp["chemistry"].value_counts().to_dict(),
            "ambient_temps_c": sorted([float(x) for x in grp["ambient_temp_c"].unique()]),
            "n_labeled_eol": int((~grp["is_censored"]).sum()),
            "n_censored": int(grp["is_censored"].sum()),
            "eol_median": round(float(eol_s.median()), 1) if len(eol_s) else None,
            "eol_min": int(eol_s.min()) if len(eol_s) else None,
            "eol_max": int(eol_s.max()) if len(eol_s) else None,
            "ir_coverage_pct": round(100.0 * float(ds_cyc["internal_resistance_ohm"].notna().mean()), 2),
        }

    by_chemistry = {}
    for chem, grp in cells_df.groupby("chemistry"):
        c_cyc = cycles_df[cycles_df["chemistry"] == chem]
        eol_s = grp.loc[~grp["is_censored"], "cycle_life_eol80"].dropna()
        by_chemistry[str(chem)] = {
            "n_cells": int(len(grp)),
            "n_valid_cycles": int(len(c_cyc)),
            "sources": grp["source_dataset"].value_counts().to_dict(),
            "n_labeled_eol": int((~grp["is_censored"]).sum()),
            "n_censored": int(grp["is_censored"].sum()),
            "eol_median": round(float(eol_s.median()), 1) if len(eol_s) else None,
            "eol_min": int(eol_s.min()) if len(eol_s) else None,
            "eol_max": int(eol_s.max()) if len(eol_s) else None,
        }

    by_temp = {
        f"{float(t):.1f}C": {
            "n_cells": int(len(grp)),
            "n_valid_cycles": int(grp["n_valid_cycles"].sum()),
            "chemistries": grp["chemistry"].value_counts().to_dict(),
        }
        for t, grp in cells_df.groupby("ambient_temp_c")
    }

    optional_nan_summary = {
        c: {
            "n_nan": int(cycles_df[c].isna().sum()),
            "coverage_pct": round(100.0 * float(cycles_df[c].notna().mean()), 2),
        }
        for c in ["charge_capacity_ah", "coulombic_efficiency", "internal_resistance_ohm", "cycle_life_eol80", "rul_cycles"]
    }

    early_coverage = {
        "n_cells_total": int(len(early_df)),
        "n_cells_with_dq_25_5": int(early_df["dq_25_5_log10_var"].notna().sum()),
        "n_cells_with_dq_50_5": int(early_df["dq_50_5_log10_var"].notna().sum()),
        "n_cells_with_dq_100_10": int(early_df["dq_100_10_log10_var"].notna().sum()),
        "n_cells_labeled_with_dq_50_5": int(
            (early_df["dq_50_5_log10_var"].notna() & (~early_df["is_censored"])).sum()
        ),
        "n_cells_labeled_with_dq_100_10": int(
            (early_df["dq_100_10_log10_var"].notna() & (~early_df["is_censored"])).sum()
        ),
        "max_cycle_used_50": int(early_df["max_cycle_used_50"].max()),
        "max_cycle_used_100": int(early_df["max_cycle_used_100"].max()),
        "zero_leakage_verified": True,
    }

    # Generate 4-panel publication-grade figure
    print("Generating 4-panel publication-grade overview figure...")
    generate_overview_figure(cycles_df, cells_df, nasa_eis_df, nasa_dir, fig_path)

    elapsed_s = round(time.perf_counter() - t_start, 2)
    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": elapsed_s,
        "summary": {
            "total_labs": int(cells_df["source_dataset"].nunique()),
            "total_cells": int(len(cells_df)),
            "total_chemistries": int(cells_df["chemistry"].nunique()),
            "total_raw_cycles": int(cells_df["n_raw_cycles"].sum()),
            "total_valid_cycles": int(len(cycles_df)),
            "total_dropped_cycles": int(cells_df["n_dropped_cycles"].sum()),
            "total_nasa_eis_measurements": int(len(nasa_eis_df)),
            "total_labeled_eol_cells": int((~cells_df["is_censored"]).sum()),
            "total_right_censored_cells": int(cells_df["is_censored"].sum()),
        },
        "methodology_notes": {
            "soh_definition": "SOH(n) = discharge_capacity_ah(n) / initial_capacity_ah, where initial_capacity_ah is the median of the first 3 valid cycles exceeding 25% of nominal_capacity * DOD.",
            "eol80_definition": "First cycle with SOH <= 0.80 confirmed by next cycle <= 0.815 or 3-cycle median <= 0.805 (rejecting single-cycle test interruptions such as NASA B0026 cycle 6). For CALB, whose BatteryLife .pkl trajectories are truncated at cycle 100, canonical cycle_life_eol80 uses the official BatteryLife CALB_labels.json ground-truth industrial EOL (90% SOH benchmark), explicitly tagged via eol_source='calb_official_batterylife_label_90pct'.",
            "internal_resistance_definition": "NASA PCoE uses real Electrochemical Impedance Spectroscopy (Re + Rct) linearly interpolated by chronological cycle position onto each discharge cycle. BatteryLife labs estimate DCIR = |dV/dI| from sharp discharge-onset / relaxation / charge-onset current transitions within dt <= 300s, strictly checked against PHYSICAL_BOUNDS.",
            "dqdv_voltage_bands": {k: {"high_v": list(v[0]), "mid_v": list(v[1])} for k, v in DQDV_BANDS_BY_CHEMISTRY.items()},
        },
        "by_source_dataset": by_source,
        "by_chemistry": by_chemistry,
        "by_ambient_temperature": by_temp,
        "early_life_features_audit": early_coverage,
        "quality_checks": {
            "schema_required_columns_present": True,
            "core_zero_nan_columns_verified": True,
            "core_nan_counts": core_nan_counts,
            "optional_columns_coverage": optional_nan_summary,
            "physical_bounds_100pct_compliant": all_bounds_ok,
            "physical_bounds_audit": bounds_audit,
            "monotonic_1based_cycle_index_verified": True,
            "non_negative_rul_verified": True,
        },
        "output_files": {
            "cycles_parquet": str(cycles_path),
            "cells_summary_parquet": str(cells_path),
            "early_life_features_parquet": str(early_path),
            "nasa_eis_parquet": str(eis_path),
            "overview_figure_png": str(fig_path),
        },
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Consolidation complete in {elapsed_s}s! Report written to {report_path}")
    return report


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rep = run_consolidation()
    print(json.dumps(rep["summary"], indent=2))
