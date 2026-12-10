"""
BOLD BET #3 Execution & Publication Figure Suite:
  - Study A: Autonomous Conformal-Safe Fast-Charging Policy Discovery in REAL PyBaMM DFN
             (OKane2022, IDAKLUSolver) across (5°C, 15°C, 25°C) x (Fresh 100%, Aged ~88% SOH)
  - Study B: Data-Volume Power-Law Scaling Curves (DCTG-PIH vs LightGBM-Direct),
             6-Stage Modality Ablation Ladder (M0 -> M5), and Complete 5x5 LOCO
             Cross-Chemistry Transfer & Safety Matrix across all 133 Real Cells / 131,356 Cycles.

Outputs:
  - artifacts/experiments/bold_bet3_discovery_scaling.json
  - artifacts/figures/bold_bet3_safe_policy_discovery.png
  - artifacts/figures/bold_bet3_scaling_laws_loco.png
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
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dctg.ml_engine import build_causal_cycle_features, stratified_cell_split
from dctg.policy_discovery import (
    run_complete_5x5_loco_matrix,
    run_data_volume_scaling_law,
    run_modality_ablation_ladder,
    run_study_a_policy_discovery,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_bold_bet3")

# Register Matplotlib's bundled DejaVu/STIX TTF fonts explicitly for sandbox portability
import matplotlib.font_manager as _fm
_mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
if _mpl_ttf.exists():
    for _ttf in _mpl_ttf.glob("*.ttf"):
        try:
            _fm.fontManager.addfont(str(_ttf))
        except Exception:
            pass

# Publication styling consistent with DCTG suite
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "figure.dpi": 180,
        "savefig.dpi": 220,
    }
)


def plot_study_a_policy_discovery(study_a: Dict[str, Any], out_path: Path) -> None:
    """
    Generate Figure 1: `bold_bet3_safe_policy_discovery.png` (2x2 layout, zero overlap).
      (A) Discovered State-Adaptive 4-Stage C-Rate Schedules across 5°C/15°C/25°C x Fresh/Aged
      (B) 3x2 (Temperature x Aging) Plating LLI Reduction Heatmap & Matched-Time Scorecard
      (C) Real PyBaMM DFN Anode Surface Potential (phi_s - phi_e) Trajectory (15°C Fresh & Aged)
      (D) Conformal Plating Safety Barrier Rejections vs Safe Evaluations across 6 State Cells
    """
    states = study_a["states"]
    agg = study_a["aggregate_summary"]

    fig = plt.figure(figsize=(15.5, 10.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.28, left=0.065, right=0.965, top=0.89, bottom=0.075)

    fig.suptitle(
        "BOLD BET #3 (Study A): Autonomous Conformal-Safe Fast-Charging Policy Discovery in Real PyBaMM DFN (OKane2022)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    fig.text(
        0.5,
        0.927,
        (
            f"3×2 (Temperature × Aging) Matrix | 10-Cycle Coupled DFN Verification (10%→80% SOC) | "
            f"Mean Plating LLI: −{agg['mean_plating_lli_reduction_pct']:.1f}% | "
            f"Conformal Barrier Blocked {agg['total_unsafe_candidates_blocked']}/{agg['total_candidates_proposed_guarded']} Unsafe Candidates "
            f"({agg['overall_post_barrier_safety_pct']:.1f}% Post-Barrier Safety)"
        ),
        ha="center",
        fontsize=9.4,
        color="#334155",
    )

    # -------------------------------------------------------------------------
    # Panel A: Discovered 4-Stage C-Rate Trajectories across all 6 conditions
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    temp_colors = {5.0: "#2563EB", 15.0: "#0D9488", 25.0: "#D97706"}
    stage_x = np.array([1, 2, 3, 4], dtype=float)

    for sid, rec in states.items():
        cond = rec["condition"]
        t_c = float(cond["temp_c"])
        is_aged = cond["aging_state"] == "Aged"
        c_rates = rec["discovered_c_rates"]
        col = temp_colors[t_c]
        ls = "--" if is_aged else "-"
        mk = "s" if is_aged else "o"
        lbl = f"{int(t_c)}°C {'Aged (88%)' if is_aged else 'Fresh (100%)'}  [Base {cond['baseline_c_rate']:.1f}C]"
        ax_a.plot(
            stage_x,
            c_rates,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=6.2,
            linewidth=2.2 if not is_aged else 1.85,
            alpha=0.95 if not is_aged else 0.85,
            label=lbl,
        )
        # Annotate end-stage C-rate gently on right
        ax_a.scatter([0.78], [cond["baseline_c_rate"]], color=col, marker="D", s=26, alpha=0.65)

    ax_a.axvline(0.90, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax_a.text(0.78, 3.28, "Base\nCC-CV", ha="center", va="top", fontsize=7.6, color="#475569", fontweight="bold")
    ax_a.set_xlim(0.55, 4.30)
    ax_a.set_ylim(0.25, 3.45)
    ax_a.set_xticks([1, 2, 3, 4])
    ax_a.set_xticklabels(["Stage 1\n(0–20% t)", "Stage 2\n(20–45% t)", "Stage 3\n(45–72% t)", "Stage 4\n(72–100% t)"])
    ax_a.set_ylabel("Charging Current Rate [C-rate]")
    ax_a.set_title("A. Discovered State-Adaptive 4-Stage Policies $\\pi^*(T, \\mathrm{SOH})$", loc="left", pad=8)
    ax_a.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, ncol=1)

    # -------------------------------------------------------------------------
    # Panel B: 3x2 Plating LLI Reduction Heatmap with Rich Cell Callouts
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    temps = [5.0, 15.0, 25.0]
    ages = ["Fresh", "Aged"]
    mat_pl = np.zeros((3, 2), dtype=float)
    cell_texts = [["" for _ in range(2)] for _ in range(3)]

    for r_i, t_c in enumerate(temps):
        for c_i, ag in enumerate(ages):
            sid = f"T{int(t_c):02d}_{ag}"
            cmp = states[sid]["comparison"]
            mat_pl[r_i, c_i] = cmp["plating_lli_reduction_pct"]
            cell_texts[r_i][c_i] = (
                f"Plating: {-cmp['plating_lli_reduction_pct']:+.1f}%\n"
                f"Total LLI: {-cmp['total_lli_reduction_pct']:+.1f}%\n"
                f"Margin: {cmp['anode_margin_gain_mv']:+.0f} mV\n"
                f"Time Δt: {cmp['charge_time_diff_pct']:+.1f}%"
            )

    vmin = max(0.0, float(np.min(mat_pl)) - 8.0)
    vmax = min(100.0, float(np.max(mat_pl)) + 6.0)
    im = ax_b.imshow(mat_pl, cmap="YlGn", aspect="auto", vmin=vmin, vmax=vmax)
    for r_i in range(3):
        for c_i in range(2):
            val = mat_pl[r_i, c_i]
            txt_col = "white" if (val - vmin) / max(vmax - vmin, 1e-6) > 0.62 else "#0F172A"
            ax_b.text(
                c_i,
                r_i,
                cell_texts[r_i][c_i],
                ha="center",
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color=txt_col,
                linespacing=1.32,
            )

    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Fresh Cell\n(100% SOH, 5 nm SEI)", "Aged Cell\n(~88% SOH, 80 nm SEI)"])
    ax_b.set_yticks([0, 1, 2])
    ax_b.set_yticklabels(["5°C\n(Cold)", "15°C\n(Cool)", "25°C\n(Nominal)"])
    ax_b.set_title("B. 10-Cycle DFN Verified Gains: Plating & Total LLI Reduction", loc="left", pad=8)
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.03)
    cbar.set_label("Irreversible Plating LLI Reduction [%]", fontsize=8.8)

    # -------------------------------------------------------------------------
    # Panel C: Real PyBaMM DFN Anode Surface Potential Trajectories (15°C Fresh & Aged)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    s_fresh = states["T15_Fresh"]
    s_aged = states["T15_Aged"]

    # Fresh 15°C
    bf_tr = s_fresh["baseline_cccv_verify"]["cycle1_trace"]
    of_tr = s_fresh["discovered_policy_verify"]["cycle1_trace"]
    # Aged 15°C
    ba_tr = s_aged["baseline_cccv_verify"]["cycle1_trace"]
    oa_tr = s_aged["discovered_policy_verify"]["cycle1_trace"]

    ax_c.axhline(0.0, color="#DC2626", linestyle="-", linewidth=1.3, alpha=0.85, label="Thermodynamic Li-Plating Onset (0 mV)")
    ax_c.axhspan(-320, 0.0, color="#FEE2E2", alpha=0.25)

    ax_c.plot(bf_tr["t_min"], bf_tr["phi_sep_mv"], color="#991B1B", linestyle="--", linewidth=1.9,
              label=f"15°C Fresh CC-CV 2.5C (min {s_fresh['comparison']['phi_sep_min_baseline_mv']:.0f} mV)")
    ax_c.plot(of_tr["t_min"], of_tr["phi_sep_mv"], color="#0D9488", linestyle="-", linewidth=2.4,
              label=f"15°C Fresh $\\pi^*$ Safe (min {s_fresh['comparison']['phi_sep_min_discovered_mv']:.0f} mV)")
    ax_c.plot(ba_tr["t_min"], ba_tr["phi_sep_mv"], color="#EA580C", linestyle=":", linewidth=2.0,
              label=f"15°C Aged CC-CV 2.0C (min {s_aged['comparison']['phi_sep_min_baseline_mv']:.0f} mV)")
    ax_c.plot(oa_tr["t_min"], oa_tr["phi_sep_mv"], color="#1D4ED8", linestyle="-.", linewidth=2.2,
              label=f"15°C Aged $\\pi^*$ Safe (min {s_aged['comparison']['phi_sep_min_discovered_mv']:.0f} mV)")

    # Show conformal safety barrier line for 15°C Fresh
    phi_bar_f = s_fresh["conformal_barrier"]["phi_safe_threshold_mv"]
    ax_c.axhline(phi_bar_f, color="#0F766E", linestyle=":", linewidth=1.2, alpha=0.85)
    ax_c.text(
        max(bf_tr["t_min"]) * 0.99,
        phi_bar_f + 5.0,
        f"Conformal Barrier (15°C Fresh): {phi_bar_f:.0f} mV",
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#0F766E",
        fontweight="bold",
    )

    y_min_c = min(
        s_fresh["comparison"]["phi_sep_min_baseline_mv"],
        s_aged["comparison"]["phi_sep_min_baseline_mv"],
    ) - 30.0
    ax_c.set_ylim(y_min_c, 155.0)
    ax_c.set_xlabel("Fast-Charge Time [min] (Exact 10%→80% SOC)")
    ax_c.set_ylabel("Anode Surface Potential $\\phi_s - \\phi_e$ [mV vs Li/Li$^+$]")
    ax_c.set_title("C. Real PyBaMM DFN Anode Plating Potential (15°C Fresh vs Aged)", loc="left", pad=8)
    ax_c.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5)

    # -------------------------------------------------------------------------
    # Panel D: Conformal Safety Barrier Candidate Rejection Audit across 6 States
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    sids = list(states.keys())
    x_pos = np.arange(len(sids))
    labels_d = [
        f"{int(states[s]['condition']['temp_c'])}°C\n{states[s]['condition']['aging_state']}"
        for s in sids
    ]
    n_blocked = [states[s]["conformal_barrier"]["total_unsafe_blocked_by_barrier"] for s in sids]
    n_approved = [
        states[s]["conformal_barrier"]["total_candidates_proposed"] - states[s]["conformal_barrier"]["total_unsafe_blocked_by_barrier"]
        for s in sids
    ]
    q_phis = [states[s]["conformal_barrier"]["final_q_phi_mv"] for s in sids]
    breaches = [states[s]["conformal_barrier"]["post_barrier_true_breaches"] for s in sids]
    evals = [states[s]["conformal_barrier"]["total_approved_dfn_evaluated"] for s in sids]

    b1 = ax_d.bar(x_pos, n_blocked, width=0.56, color="#DC2626", alpha=0.86, label="Unsafe Candidates Blocked by Conformal Barrier")
    b2 = ax_d.bar(x_pos, n_approved, width=0.56, bottom=n_blocked, color="#0D9488", alpha=0.82, label="Conformal-Certified Safe Candidate Pool")

    max_h = max(b + a for b, a in zip(n_blocked, n_approved))
    ax_d.set_ylim(0, max_h * 1.28)
    for i, (blk, app, qv, br, ev) in enumerate(zip(n_blocked, n_approved, q_phis, breaches, evals)):
        pct_blk = 100.0 * blk / max(blk + app, 1)
        if blk >= 20:
            ax_d.text(i, blk * 0.5, f"{blk}\n({pct_blk:.0f}%)", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        ax_d.text(
            i,
            blk + app + 4.5,
            f"$q_\\phi$={qv:.0f}mV\n{ev-br}/{ev} safe",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#0F172A",
            fontweight="bold",
        )

    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(labels_d)
    ax_d.set_ylabel("Evolutionary Candidate Schedules (Gens 1–4)")
    ax_d.set_title("D. Conformal Plating Safety Barrier Audit Across State Matrix", loc="left", pad=8)
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    logger.info("Saved Study A figure -> %s", out_path)


def plot_study_b_scaling_and_loco(study_b: Dict[str, Any], out_path: Path) -> None:
    """
    Generate Figure 2: `bold_bet3_scaling_laws_loco.png` (2x2 layout, zero overlap).
      (A) Data-Volume Power-Law Scaling Curves: DCTG-PIH vs LightGBM-Direct + Sample Efficiency Multiplier
      (B) 6-Stage Multi-Modal Feature & UQ Ablation Waterfall (M0 -> M5)
      (C) Complete 5-Chemistry LOCO (4->1): Zero-Shot ML vs 3-Shot Recovery + Laya-v2 OOD & ACI Cov
      (D) Complete 5x5 Pairwise Cross-Chemistry Zero-Shot Transfer Matrix (CW-MAE [% SOH])
    """
    sc1 = study_b["scaling_law_1_data_volume"]
    sc2 = study_b["scaling_law_2_modality_ladder"]
    loco = study_b["complete_5x5_loco"]

    fig = plt.figure(figsize=(15.8, 10.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30, left=0.065, right=0.96, top=0.89, bottom=0.075)

    se = sc1["sample_efficiency"]
    loco_sum = loco["summary"]
    fig.suptitle(
        "BOLD BET #3 (Study B): Multi-Modal Battery Foundation Scaling Laws & Complete 5×5 LOCO Transfer Matrix",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    fig.text(
        0.5,
        0.927,
        (
            f"133 Real Cells / 131,356 Cycles / 5 Chemistries / 6 Labs | "
            f"DCTG Sample Efficiency: {se['sample_efficiency_multiplier_x']:.1f}× vs Pure ML | "
            f"M0→M5 MAE −{sc2['cumulative_mae_reduction_m0_to_m5_pct']:.1f}%, Width −{sc2['cumulative_width_reduction_m0_to_m5_pct']:.1f}% | "
            f"5-Chem LOCO 3-Shot Recovery: −{loco_sum['mean_mae_recovery_pct']:.1f}% MAE ({loco_sum['mean_three_shot_aci_cov']*100:.1f}% ACI Cov)"
        ),
        ha="center",
        fontsize=9.2,
        color="#334155",
    )

    # -------------------------------------------------------------------------
    # Panel A: Data-Volume Power-Law Scaling Curves (N = 8..79 x 5 seeds)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    pts = sc1["curve_points"]
    ns = np.array([p["n_train_cells"] for p in pts], dtype=float)
    pih_m = np.array([p["dctg_pih_mae_mean"] * 100.0 for p in pts])
    pih_s = np.array([p["dctg_pih_mae_std"] * 100.0 for p in pts])
    lgb_m = np.array([p["lgb_direct_mae_mean"] * 100.0 for p in pts])
    lgb_s = np.array([p["lgb_direct_mae_std"] * 100.0 for p in pts])

    fp = sc1["power_law_fit_dctg_pih"]
    fl = sc1["power_law_fit_lgb_direct"]
    n_dense = np.linspace(6.5, 84.0, 200)
    y_fit_pih = (fp["a"] * np.power(n_dense, -fp["beta"]) + fp["c"]) * 100.0
    y_fit_lgb = (fl["a"] * np.power(n_dense, -fl["beta"]) + fl["c"]) * 100.0

    ax_a.errorbar(ns, lgb_m, yerr=lgb_s, fmt="s", color="#DC2626", capsize=4, markersize=6.5, linewidth=1.6,
                  label=f"LightGBM-Direct ($\\beta={fl['beta']:.2f}$, $R^2={fl['r2']:.3f}$)")
    ax_a.plot(n_dense, y_fit_lgb, color="#DC2626", linestyle="--", linewidth=1.8, alpha=0.85)

    ax_a.errorbar(ns, pih_m, yerr=pih_s, fmt="o", color="#0D9488", capsize=4, markersize=6.8, linewidth=1.6,
                  label=f"DCTG-PIH Hybrid ($\\beta={fp['beta']:.2f}$, $R^2={fp['r2']:.3f}$)")
    ax_a.plot(n_dense, y_fit_pih, color="#0D9488", linestyle="-", linewidth=2.3, alpha=0.95)

    # Sample-efficiency horizontal arrow at LightGBM N=79 MAE level
    y_ref = se["lgb_direct_mae_at_79_cells"] * 100.0
    n_eq = se["dctg_cells_needed_to_match_lgb79"]
    ax_a.axhline(y_ref, color="#64748B", linestyle=":", linewidth=1.1, alpha=0.75)
    if n_eq < 72.0:
        ax_a.annotate(
            "",
            xy=(max(n_eq, 8.0), y_ref),
            xytext=(79.0, y_ref),
            arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.9),
        )
        mid_x = np.sqrt(max(n_eq, 8.0) * 79.0)
        ax_a.text(
            mid_x,
            y_ref + 0.14,
            f"{se['sample_efficiency_multiplier_x']:.1f}× Sample Efficiency\n(DCTG needs ~{n_eq:.1f} cells to match LGB@79)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8),
        )

    ax_a.set_xscale("log")
    ax_a.set_xticks([8, 16, 32, 56, 79])
    ax_a.get_xaxis().set_major_formatter(mtick.ScalarFormatter())
    ax_a.xaxis.set_minor_formatter(mtick.NullFormatter())
    ax_a.set_xlim(6.5, 92)
    y_top_a = max(float(np.max(lgb_m + lgb_s)), y_ref + 0.7) * 1.12
    y_bot_a = max(0.0, float(np.min(pih_m - pih_s)) * 0.78)
    ax_a.set_ylim(y_bot_a, y_top_a)
    ax_a.set_xlabel("Training Fleet Size $N$ [Cells] (Log Scale, 5 Disjoint Seeds Each)")
    ax_a.set_ylabel("Unseen 27-Cell Test CW-MAE [% SOH]")
    ax_a.set_title("A. Data-Volume Power Law: $\\mathrm{MAE}(N) = a N^{-\\beta} + c$", loc="left", pad=8)
    ax_a.grid(True, which="both", linestyle="--", alpha=0.30, color="#CBD5E1")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel B: 6-Stage Feature & Calibration Modality Ablation Ladder (M0 -> M5)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    stages = sc2["stages"]
    x_s = np.arange(len(stages))
    maes_b = [s["cell_weighted_mae"] * 100.0 for s in stages]
    widths_b = [s["mean_interval_width"] * 100.0 for s in stages]
    covs_b = [s["conformal_coverage"] * 100.0 for s in stages]
    short_labels = [
        "M0\nCyc+T+V",
        "M1\n+DCIR/EIS",
        "M2\n+dQ/dV ICA",
        "M3\n+Physics\nPrior",
        "M4\n+Causal\nLags+HetUQ",
        "M5\n+Online\nACI",
    ]
    bar_cols = ["#94A3B8", "#64748B", "#3B82F6", "#0EA5E9", "#0D9488", "#0F766E"]

    bars = ax_b.bar(x_s, maes_b, width=0.54, color=bar_cols, alpha=0.88, edgecolor="#1E293B", linewidth=0.6, label="Test CW-MAE [% SOH]")
    ax_b.set_ylim(0, max(maes_b) * 1.32)
    for i, (m_val, st) in enumerate(zip(maes_b, stages)):
        if i == 0:
            lbl_top = f"{m_val:.2f}%"
        elif i == 5:
            lbl_top = f"{m_val:.2f}%\n(Cov {covs_b[i]:.1f}%)"
        else:
            d_pct = st["marginal_mae_reduction_pct"]
            lbl_top = f"{m_val:.2f}%\n({-d_pct:+.1f}%)"
        ax_b.text(i, m_val + max(maes_b) * 0.025, lbl_top, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A")

    ax_b2 = ax_b.twinx()
    ax_b2.plot(x_s, widths_b, color="#D97706", marker="D", markersize=6.2, linewidth=2.2, label="90% Interval Width [% SOH]")
    ax_b2.set_ylim(0, max(widths_b) * 1.35)
    ax_b2.set_ylabel("Mean 90% Conformal Width [% SOH]", color="#B45309")
    ax_b2.tick_params(axis="y", labelcolor="#B45309")
    for i, w_val in enumerate(widths_b):
        offset_y = max(widths_b) * 0.08 if i in (0, 4) else -max(widths_b) * 0.085
        va_align = "bottom" if offset_y > 0 else "top"
        ax_b2.text(i, w_val + offset_y, f"W={w_val:.1f}%", ha="center", va=va_align, fontsize=7.4, fontweight="bold", color="#B45309")

    ax_b.set_xticks(x_s)
    ax_b.set_xticklabels(short_labels, fontsize=8.0)
    ax_b.set_ylabel("Unseen 27-Cell Test CW-MAE [% SOH]")
    ax_b.set_title("B. 6-Stage Modality Ablation Ladder (M0 → M5)", loc="left", pad=8)
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.30, color="#CBD5E1")
    ax_b.spines["top"].set_visible(False)
    ax_b2.spines["top"].set_visible(False)

    # Combined clean legend
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel C: Complete 5-Chemistry LOCO (4 -> 1) Zero-Shot vs 3-Shot Recovery
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    chems = loco["chemistries"]
    loco_d = loco["loco_4_to_1"]
    x_c = np.arange(len(chems))
    w_bar = 0.34

    zs_maes = [loco_d[c]["zero_shot_unguarded_ml"]["cell_weighted_mae"] * 100.0 for c in chems]
    s3_maes = [loco_d[c]["three_shot_adaptation"]["cell_weighted_mae_mean"] * 100.0 for c in chems]
    s3_stds = [loco_d[c]["three_shot_adaptation"]["cell_weighted_mae_std"] * 100.0 for c in chems]
    ood_dets = [loco_d[c]["laya_v2_ood"]["ood_detection_rate_cycle_pct"] for c in chems]
    aci_covs = [loco_d[c]["three_shot_adaptation"]["online_aci_coverage"] * 100.0 for c in chems]

    ax_c.bar(x_c - w_bar / 2, zs_maes, width=w_bar, color="#EF4444", alpha=0.86, edgecolor="#7F1D1D", linewidth=0.6,
             label="Zero-Shot Unguarded ML (4→1 LOCO)")
    ax_c.bar(x_c + w_bar / 2, s3_maes, yerr=s3_stds, capsize=3, width=w_bar, color="#0D9488", alpha=0.90, edgecolor="#115E59", linewidth=0.6,
             label="3-Shot Probed DCTG-PIH + Online ACI")

    ymax_c = max(zs_maes) * 1.32
    ax_c.set_ylim(0, ymax_c)
    for i, c in enumerate(chems):
        ax_c.text(x_c[i] - w_bar / 2, zs_maes[i] + ymax_c * 0.015, f"{zs_maes[i]:.1f}%", ha="center", va="bottom",
                  fontsize=7.6, fontweight="bold", color="#991B1B")
        ax_c.text(x_c[i] + w_bar / 2, s3_maes[i] + s3_stds[i] + ymax_c * 0.015, f"{s3_maes[i]:.1f}%", ha="center", va="bottom",
                  fontsize=7.6, fontweight="bold", color="#0F766E")
        # Clean pill annotation showing Laya OOD Detection & 3-Shot ACI coverage
        top_y = max(zs_maes[i], s3_maes[i] + s3_stds[i]) + ymax_c * 0.095
        ax_c.text(
            x_c[i],
            min(top_y, ymax_c * 0.90),
            f"OOD: {ood_dets[i]:.0f}%\nACI: {aci_covs[i]:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
        )

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([f"{c}\n(n={loco_d[c]['n_held_out_cells']})" for c in chems])
    ax_c.set_ylabel("Held-Out Chemistry CW-MAE [% SOH]")
    ax_c.set_title("C. Complete 5-Chemistry LOCO (4→1): OOD Detection & 3-Shot Recovery", loc="left", pad=8)
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.30, color="#CBD5E1")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel D: Complete 5x5 Pairwise Cross-Chemistry Zero-Shot Transfer Heatmap
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    pw = np.asarray(loco["pairwise_5x5_transfer_mae"]["dctg_pih_cw_mae"], dtype=float) * 100.0
    vmax_d = min(22.0, float(np.percentile(pw, 95)) * 1.15)
    im_d = ax_d.imshow(pw, cmap="RdYlGn_r", aspect="auto", vmin=1.0, vmax=vmax_d)

    for i in range(len(chems)):
        for j in range(len(chems)):
            val = pw[i, j]
            norm_v = (val - 1.0) / max(vmax_d - 1.0, 1e-6)
            txt_col = "white" if (norm_v > 0.72 or norm_v < 0.14) else "#0F172A"
            tag = " (ID)" if i == j else ""
            ax_d.text(
                j,
                i,
                f"{val:.2f}%{tag}",
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold" if i == j else "normal",
                color=txt_col,
            )

    ax_d.set_xticks(np.arange(len(chems)))
    ax_d.set_xticklabels(chems)
    ax_d.set_yticks(np.arange(len(chems)))
    ax_d.set_yticklabels(chems)
    ax_d.set_xlabel("Target Test Chemistry (Zero-Shot; Diagonal = Cell-Disjoint In-Domain)")
    ax_d.set_ylabel("Source Training Chemistry")
    ax_d.set_title("D. 5×5 Pairwise Cross-Chemistry Transfer Matrix (DCTG-PIH CW-MAE)", loc="left", pad=8)
    cbar_d = fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.03)
    cbar_d.set_label("Cell-Weighted SOH MAE [% SOH]", fontsize=8.6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    logger.info("Saved Study B figure -> %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute BOLD BET #3: Autonomous Policy Discovery & Scaling Laws")
    parser.add_argument("--plot-only", action="store_true", help="Re-generate figures from saved JSON only")
    parser.add_argument("--workers", type=int, default=3, help="Parallel PyBaMM DFN workers for Study A")
    args = parser.parse_args()

    json_path = ROOT / "artifacts" / "experiments" / "bold_bet3_discovery_scaling.json"
    fig_a_path = ROOT / "artifacts" / "figures" / "bold_bet3_safe_policy_discovery.png"
    fig_b_path = ROOT / "artifacts" / "figures" / "bold_bet3_scaling_laws_loco.png"

    if args.plot_only:
        logger.info("Plot-only mode: loading %s", json_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        plot_study_a_policy_discovery(payload["study_a_policy_discovery"], fig_a_path)
        plot_study_b_scaling_and_loco(payload["study_b_scaling_and_loco"], fig_b_path)
        return

    t_all = time.perf_counter()

    # =========================================================================
    # STUDY A: Autonomous Conformal-Safe Fast-Charging Policy Discovery (PyBaMM DFN)
    # =========================================================================
    logger.info("=== STARTING STUDY A: Autonomous Conformal-Safe Policy Discovery (PyBaMM DFN OKane2022) ===")
    study_a = run_study_a_policy_discovery(
        n_generations=4,
        n_init=10,
        pool_size=48,
        evals_per_gen=3,
        n_verify_cycles=10,
        max_workers=args.workers,
        seed=42,
    )

    # =========================================================================
    # STUDY B: Scaling Laws & Complete 5x5 LOCO Transfer Matrix (133 Cells / 131,356 Cycles)
    # =========================================================================
    logger.info("=== STARTING STUDY B: Data Scaling Laws, Modality Ablation & 5x5 LOCO Matrix ===")
    cycles_path = ROOT / "data" / "consolidated" / "cycles.parquet"
    raw_df = pd.read_parquet(cycles_path)
    feat_df = build_causal_cycle_features(raw_df, horizon=50)
    train_cells, cal_cells, test_cells = stratified_cell_split(feat_df, train_frac=0.60, cal_frac=0.20, seed=42)
    logger.info(
        "Lakehouse loaded: %d cycles / %d cells | Canonical split: %d train / %d cal / %d test",
        len(feat_df),
        feat_df["cell_id"].nunique(),
        len(train_cells),
        len(cal_cells),
        len(test_cells),
    )

    t_b = time.perf_counter()
    sc1 = run_data_volume_scaling_law(
        feat_df,
        train_cells=train_cells,
        cal_cells=cal_cells,
        test_cells=test_cells,
        n_grid=(8, 16, 32, 56, 79),
        seeds=(11, 22, 33, 44, 55),
    )
    sc2 = run_modality_ablation_ladder(
        feat_df,
        train_cells=train_cells,
        cal_cells=cal_cells,
        test_cells=test_cells,
        alpha=0.10,
        seed=42,
    )
    loco = run_complete_5x5_loco_matrix(
        feat_df,
        k_shot=3,
        seeds=(42, 101, 202),
        alpha=0.10,
    )
    study_b = {
        "lakehouse": {
            "total_cells": int(feat_df["cell_id"].nunique()),
            "total_cycles": int(len(feat_df)),
            "train_cells": len(train_cells),
            "cal_cells": len(cal_cells),
            "test_cells": len(test_cells),
        },
        "scaling_law_1_data_volume": sc1,
        "scaling_law_2_modality_ladder": sc2,
        "complete_5x5_loco": loco,
        "total_runtime_s": round(float(time.perf_counter() - t_b), 2),
    }

    payload = {
        "experiment": "BOLD_BET_3_AUTONOMOUS_POLICY_DISCOVERY_AND_SCALING_LAWS",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_s": round(float(time.perf_counter() - t_all), 2),
        "study_a_policy_discovery": study_a,
        "study_b_scaling_and_loco": study_b,
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved verified results JSON -> %s", json_path)

    plot_study_a_policy_discovery(study_a, fig_a_path)
    plot_study_b_scaling_and_loco(study_b, fig_b_path)
    logger.info("ALL BOLD BET #3 COMPUTATIONS & FIGURES COMPLETED in %.1f s!", time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
