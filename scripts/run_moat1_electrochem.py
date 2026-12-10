"""
Moat 1 Execution Suite — Real Multi-Regime PyBaMM Coupled Degradation Experiments.

Runs four distinct electrochemical stress regimes on `OKane2022` (LG M50 5 Ah
NMC811/Graphite-SiOx) using DFN with automatic SPMe stiffness fallback:
  1. Baseline Mild      (25 C, 0.5C chg / 1.0C dchg, 15 cycles)
  2. Fast-Charge        (25 C, 2.5C chg / 1.0C dchg, 15 cycles)
  3. Cold-Charge        ( 5 C, 1.5C chg / 1.0C dchg, 15 cycles)
  4. Hot-Aging          (45 C, 1.0C chg / 1.0C dchg, 15 cycles)

Outputs:
  - artifacts/experiments/moat1_electrochem.json
  - artifacts/figures/moat1_mechanistic_decomposition.png
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure workspace `src/` is importable
ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dctg.electrochem_core import (
    MechanisticDegradationPrior,
    PyBaMMCoupledRunner,
    RegimeConfig,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_moat1")


def build_regimes(n_cycles: int = 15) -> List[RegimeConfig]:
    return [
        RegimeConfig(
            name="baseline_25C_0p5C",
            label="Baseline (25°C, 0.5C)",
            ambient_temp_c=25.0,
            charge_c_rate=0.5,
            discharge_c_rate=1.0,
            n_cycles=n_cycles,
            description="Nominal LG M50 rated charging; SEI + SEI-on-cracks dominated, plating-safe.",
        ),
        RegimeConfig(
            name="fast_charge_25C_2p5C",
            label="Fast-Charge (25°C, 2.5C)",
            ambient_temp_c=25.0,
            charge_c_rate=2.5,
            discharge_c_rate=1.0,
            n_cycles=n_cycles,
            description="Aggressive room-temperature fast charge; anode crosses < 0 V vs Li/Li+ triggering plating.",
        ),
        RegimeConfig(
            name="cold_charge_5C_1p5C",
            label="Cold-Charge (5°C, 1.5C)",
            ambient_temp_c=5.0,
            charge_c_rate=1.5,
            discharge_c_rate=1.0,
            n_cycles=n_cycles,
            description="Sub-ambient sluggish kinetics/diffusion; severe Li plating + stress-driven LAM_ne.",
        ),
        RegimeConfig(
            name="hot_aging_45C_1C",
            label="Hot-Aging (45°C, 1.0C)",
            ambient_temp_c=45.0,
            charge_c_rate=1.0,
            discharge_c_rate=1.0,
            n_cycles=n_cycles,
            description="Elevated temperature Arrhenius-accelerated SEI growth; fast kinetics suppress plating.",
        ),
    ]


def verify_prior_jacobian(prior: MechanisticDegradationPrior) -> float:
    """Numerically verify analytical Jacobian against central finite differences."""
    cycles = np.array([1.0, 5.0, 10.0, 15.0])
    temps = np.array([5.0, 25.0, 35.0, 45.0])
    j_analytic = prior.jacobian_wrt_params(cycles, temps)
    p = prior.params
    assert p is not None
    theta = np.array([p.a_sei_ref, p.ea_j_mol, p.a_cyc, p.a_knee, p.n_knee], dtype=float)
    eps_vec = np.array([1e-7, 1.0, 1e-7, 1e-8, 1e-4])
    j_fd = np.zeros_like(j_analytic)
    t_k = temps + 273.15
    for k in range(5):
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += eps_vec[k]
        tm[k] -= eps_vec[k]
        fp = MechanisticDegradationPrior.evaluate_soh(cycles, t_k, *tp)
        fm = MechanisticDegradationPrior.evaluate_soh(cycles, t_k, *tm)
        j_fd[:, k] = (fp - fm) / (2.0 * eps_vec[k])
    max_rel_err = float(np.max(np.abs(j_analytic - j_fd) / np.maximum(np.abs(j_fd), 1e-10)))
    return max_rel_err


def fit_joint_arrhenius_prior(results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Jointly fit MechanisticDegradationPrior across the two non-plating SEI-dominated
    temperature regimes (Baseline 25 C & Hot-Aging 45 C) to recover Arrhenius Ea.
    """
    r_base = results["baseline_25C_0p5C"]
    r_hot = results["hot_aging_45C_1C"]

    cyc = np.concatenate([
        np.asarray(r_base["trajectories"]["cycle"], dtype=float),
        np.asarray(r_hot["trajectories"]["cycle"], dtype=float),
    ])
    soh = np.concatenate([
        np.asarray(r_base["trajectories"]["soh_equilibrium"], dtype=float),
        np.asarray(r_hot["trajectories"]["soh_equilibrium"], dtype=float),
    ])
    temps = np.concatenate([
        np.full(len(r_base["trajectories"]["cycle"]), r_base["regime"]["ambient_temp_c"]),
        np.full(len(r_hot["trajectories"]["cycle"]), r_hot["regime"]["ambient_temp_c"]),
    ])

    joint_prior = MechanisticDegradationPrior().fit(
        cycles=cyc,
        soh=soh,
        temp_c=temps,
        fit_ea=True,
        enable_knee=False,
    )
    jac_max_rel_err = verify_prior_jacobian(joint_prior)
    diag = dict(joint_prior.fit_diagnostics)
    diag["regimes_used"] = ["baseline_25C_0p5C", "hot_aging_45C_1C"]
    diag["true_okane_sei_ea_j_mol"] = 38000.0
    diag["jacobian_fd_max_rel_error"] = jac_max_rel_err
    return diag


def make_figure(results: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Segoe UI", "Calibri", "Helvetica", "sans-serif"],
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CBD5E1",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
    })

    regime_order = [
        "baseline_25C_0p5C",
        "hot_aging_45C_1C",
        "fast_charge_25C_2p5C",
        "cold_charge_5C_1p5C",
    ]
    colors = {
        "baseline_25C_0p5C": "#0F766E",     # Teal
        "hot_aging_45C_1C": "#D97706",      # Amber/Orange
        "fast_charge_25C_2p5C": "#7C3AED",  # Violet
        "cold_charge_5C_1p5C": "#DC2626",   # Crimson
    }
    short_names = {
        "baseline_25C_0p5C": "Baseline\n25°C 0.5C",
        "hot_aging_45C_1C": "Hot-Aging\n45°C 1C",
        "fast_charge_25C_2p5C": "Fast-Chg\n25°C 2.5C",
        "cold_charge_5C_1p5C": "Cold-Chg\n5°C 1.5C",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.07, hspace=0.32, wspace=0.26)

    fig.suptitle(
        "DCTG Moat 1: Coupled PyBaMM (OKane2022 DFN) Mechanistic Degradation & Diagnostic Electrochemistry",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    fig.text(
        0.5,
        0.927,
        "5 Ah NMC811/Graphite-SiOx (LG M50) | Solvent-Diffusion SEI + Partially Reversible Li Plating + Particle Cracking & SEI-on-Cracks + Stress-Driven LAM",
        ha="center",
        fontsize=9.2,
        color="#475569",
    )

    # ------------------------------------------------------------------
    # Panel A: Equilibrium Capacity Fade [mAh] & Mechanistic Prior Fit
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    for key in regime_order:
        r = results[key]
        cyc = np.asarray(r["trajectories"]["cycle"])
        q0 = r["capacity_fade"]["equilibrium_q_initial_ah"]
        fade_mah = (q0 - np.asarray(r["trajectories"]["capacity_equilibrium_ah"])) * 1000.0
        prior_fade_mah = (1.0 - np.asarray(r["trajectories"]["soh_prior_pred"])) * q0 * 1000.0
        r2 = r["prior_fit"]["r2"]
        lbl = f"{r['regime']['label']} (R²={r2:.4f})"
        ax.plot(cyc, fade_mah, "o", color=colors[key], markersize=4.8, alpha=0.9, label=lbl)
        ax.plot(cyc, prior_fade_mah, "--", color=colors[key], linewidth=1.6, alpha=0.85)

    ax.set_title("A. Capacity Fade vs Mechanistic Physics Prior Fit")
    ax.set_xlabel("Aging Cycle Number N")
    ax.set_ylabel("Equilibrium Capacity Fade [mAh]")
    ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.1)
    ax.text(
        0.98,
        0.05,
        "Markers: PyBaMM DFN\nDashed: Analytical Prior",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.9),
    )

    # ------------------------------------------------------------------
    # Panel B: Mechanistic LLI Breakdown (SEI Planar vs SEI Cracks vs Plating) + LAM
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    x = np.arange(len(regime_order))
    width = 0.56

    sei_planar_mah = np.array([
        results[k]["mechanistic_decomposition"]["lli_sei_planar_mol"] * 96485.33212 / 3.6
        for k in regime_order
    ])
    sei_cracks_mah = np.array([
        results[k]["mechanistic_decomposition"]["lli_sei_cracks_mol"] * 96485.33212 / 3.6
        for k in regime_order
    ])
    plating_mah = np.array([
        results[k]["mechanistic_decomposition"]["lli_plating_mol"] * 96485.33212 / 3.6
        for k in regime_order
    ])

    b1 = ax.bar(x, sei_planar_mah, width, label="SEI (Planar Surface)", color="#0EA5E9", edgecolor="#0369A1", linewidth=0.6)
    b2 = ax.bar(x, sei_cracks_mah, width, bottom=sei_planar_mah, label="SEI on Particle Cracks", color="#F59E0B", edgecolor="#B45309", linewidth=0.6)
    b3 = ax.bar(x, plating_mah, width, bottom=sei_planar_mah + sei_cracks_mah, label="Irreversible Li Plating (Dead Li)", color="#EF4444", edgecolor="#991B1B", linewidth=0.6)

    totals = sei_planar_mah + sei_cracks_mah + plating_mah
    y_max = float(np.max(totals)) * 1.28
    ax.set_ylim(0, y_max)

    for i, k in enumerate(regime_order):
        md = results[k]["mechanistic_decomposition"]
        lam_ne = md["lam_ne_pct"]
        plt_sh = md["plating_share_of_lli_pct"]
        sei_sh = md["sei_share_of_lli_pct"]
        ax.text(
            x[i],
            totals[i] + y_max * 0.02,
            f"Plating: {plt_sh:.1f}%\nSEI: {sei_sh:.1f}%\nLAM_ne: {lam_ne:.3f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#0F172A",
            fontweight="bold",
        )

    ax.set_title("B. Mechanistic Side-Reaction LLI & Stress-Driven LAM")
    ax.set_xticks(x)
    ax.set_xticklabels([short_names[k] for k in regime_order], fontsize=8.5)
    ax.set_ylabel("Cumulative Irreversible Lithium Loss [mAh eq.]")
    ax.grid(True, axis="y", linestyle=":", color="#CBD5E1", alpha=0.9)
    ax.legend(loc="upper left", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel C: Anode Plating Potential Margin min(phi_s - phi_e) & SEI Growth
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    min_phi_mv = np.array([
        results[k]["resistance_and_plating_onset"]["min_anode_surface_potential_v"] * 1000.0
        for k in regime_order
    ])
    bar_colors = ["#DC2626" if v < 0 else "#0F766E" for v in min_phi_mv]
    bars = ax.bar(x, min_phi_mv, width=0.52, color=bar_colors, alpha=0.88, edgecolor="#1E293B", linewidth=0.7)
    ax.axhline(0.0, color="#0F172A", linestyle="-", linewidth=1.3)
    ax.axhspan(min(float(np.min(min_phi_mv)) * 1.38, -25.0), 0.0, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.axhspan(0.0, max(float(np.max(min_phi_mv)) * 6.0, 68.0), color="#CCFBF1", alpha=0.35, zorder=0)

    ax.set_ylim(min(float(np.min(min_phi_mv)) * 1.38, -30.0), max(float(np.max(min_phi_mv)) * 6.0, 68.0))
    for i, k in enumerate(regime_order):
        rp = results[k]["resistance_and_plating_onset"]
        val = min_phi_mv[i]
        sei_delta = rp["sei_thickness_final_nm"] - rp["sei_thickness_initial_nm"]
        dcir_g = rp["dcir_growth_mohm"]
        offset = -6.0 if val < 0 else 5.0
        va = "top" if val < 0 else "bottom"
        ax.text(
            x[i],
            val + offset,
            f"{val:+.1f} mV\nΔSEI: +{sei_delta:.2f} nm\nΔR: {dcir_g:+.2f} mΩ",
            ha="center",
            va=va,
            fontsize=7.6,
            color="#0F172A",
            fontweight="bold",
        )

    ax.text(
        0.98,
        0.95,
        "Plating-Safe Zone (φs − φe > 0 V)",
        transform=ax.transAxes,
        ha="right",
        fontsize=8.2,
        color="#0F766E",
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.02,
        0.03,
        "Lithium Plating Onset Zone (φs − φe < 0 V vs Li/Li+)",
        transform=ax.transAxes,
        fontsize=8.2,
        color="#B91C1C",
        fontweight="bold",
        va="bottom",
    )
    ax.set_title("C. Plating Onset Potential min(φs − φe), SEI Growth & ΔDCIR")
    ax.set_xticks(x)
    ax.set_xticklabels([short_names[k] for k in regime_order], fontsize=8.5)
    ax.set_ylabel("Min Anode Potential at Separator [mV vs Li/Li+]")
    ax.grid(True, axis="y", linestyle=":", color="#CBD5E1", alpha=0.9)

    # ------------------------------------------------------------------
    # Panel D: Diagnostic Electrochemistry — dQ/dV & Severson Delta-Q(V)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    # Plot Cycle 15 aged dQ/dV curves for Baseline, Hot, Cold, and Fast + Fresh Baseline reference
    ref_curves = results["baseline_25C_0p5C"]["dqdv_diagnostics"]["curves"]
    ax.plot(
        ref_curves["fresh_v_grid"],
        ref_curves["fresh_dqdv"],
        color="#64748B",
        linestyle=":",
        linewidth=1.5,
        label="Fresh Cyc 1 (25°C Ref)",
    )
    for key in regime_order:
        r = results[key]
        c = r["dqdv_diagnostics"]["curves"]
        d = r["dqdv_diagnostics"]
        lbl = f"{r['regime']['label']} (ΔVp={d['peak_shift_mv']:+.1f}mV, logVar={d['severson_log10_var_delta_q']:.2f})"
        ax.plot(
            c["aged_v_grid"],
            c["aged_dqdv"],
            color=colors[key],
            linewidth=1.65,
            label=lbl,
        )

    ax.set_xlim(3.0, 4.18)
    ax.set_ylim(0.0, 18.8)
    ax.set_title("D. Incremental Capacity (dQ/dV) & Severson ΔQ(V) Inset")
    ax.set_xlabel("Discharge Terminal Voltage [V]")
    ax.set_ylabel("|dQ/dV| [Ah/V]")
    ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.9)
    ax.legend(loc="upper left", ncol=1, fontsize=7.0)

    # Clean inset placed in open mid-left space (above dQ/dV <= 6.2 plateau, left of 3.78V peaks)
    inset = ax.inset_axes([0.09, 0.42, 0.45, 0.25])
    inset.set_facecolor("#FFFFFF")
    for key in regime_order:
        c = results[key]["dqdv_diagnostics"]["curves"]
        inset.plot(
            c["severson_v_grid"],
            np.asarray(c["severson_delta_q"]) * 1000.0,
            color=colors[key],
            linewidth=1.4,
        )
    inset.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.7)
    inset.set_title("Severson ΔQ(V) = Q15(V) − Q1(V) [mAh]", fontsize=7.2, fontweight="bold", pad=2)
    inset.tick_params(labelsize=6.6)
    inset.set_xlabel("V [V]", fontsize=6.8, labelpad=1)
    inset.grid(True, linestyle=":", color="#E2E8F0")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    logger.info("Saved figure to %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Moat 1 PyBaMM coupled degradation suite.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate figure from existing artifacts/experiments/moat1_electrochem.json.",
    )
    parser.add_argument("--cycles", type=int, default=15, help="Aging cycles per regime (default: 15).")
    args = parser.parse_args()

    json_path = ROOT / "artifacts" / "experiments" / "moat1_electrochem.json"
    fig_path = ROOT / "artifacts" / "figures" / "moat1_mechanistic_decomposition.png"

    if args.plot_only and json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        make_figure(payload["regimes"], fig_path)
        return

    t_start = time.perf_counter()
    regimes = build_regimes(n_cycles=args.cycles)
    runner = PyBaMMCoupledRunner(parameter_set="OKane2022", prefer_dfn=True)

    results: Dict[str, Dict[str, Any]] = {}
    for regime in regimes:
        logger.info(
            "Running regime '%s' (%s, %d cycles)...",
            regime.name,
            regime.label,
            regime.n_cycles,
        )
        res = runner.run_regime(regime)
        results[regime.name] = res

        cf = res["capacity_fade"]
        md = res["mechanistic_decomposition"]
        rp = res["resistance_and_plating_onset"]
        sp = res["solver_provenance"]
        logger.info(
            "  [%s | %s in %.1fs] Fade=%.2f mAh (%.3f%%) | LLI=%.4f%% (SEI=%.1f%%, Plating=%.1f%%) | "
            "LAM_ne=%.4f%% LAM_pe=%.4f%% | min_phi=%+.4f V | DCIR=%.2f->%.2f mOhm",
            regime.name,
            sp["model_used"],
            sp["runtime_seconds"],
            cf["equilibrium_fade_mah"],
            cf["equilibrium_fade_pct"],
            md["lli_total_pct"],
            md["sei_share_of_lli_pct"],
            md["plating_share_of_lli_pct"],
            md["lam_ne_pct"],
            md["lam_pe_pct"],
            rp["min_anode_surface_potential_v"],
            rp["dcir_initial_mohm"],
            rp["dcir_final_mohm"],
        )

    joint_arrhenius = fit_joint_arrhenius_prior(results)
    total_runtime_s = time.perf_counter() - t_start

    payload = {
        "experiment": "DCTG_Moat1_Mechanistic_Electrochemical_Core",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_seconds": round(total_runtime_s, 3),
        "n_regimes": len(results),
        "joint_arrhenius_prior_validation": joint_arrhenius,
        "regimes": results,
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved verified JSON results to %s (total %.2fs)", json_path, total_runtime_s)

    make_figure(results, fig_path)


if __name__ == "__main__":
    main()
