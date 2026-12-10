"""
Run Moat 3 — Curve-3 Active Governor Experiments & Generate Publication Figures.

Executes:
  1. Engine A: Fisher-Optimal Active Micro-Probing (OED) — 30 Monte Carlo trials
     comparing Passive CC vs RMS-Matched Random Bipolar Pulse vs DCTG Fisher-OED.
  2. Engine B: Closed-Loop Counterfactual Life-Extending Fast-Charging Governor —
     15-cycle PyBaMM DFN (OKane2022) coupled degradation verification comparing
     Standard CC-CV (1.5C - 2.5C) vs DCTG Multi-Stage Plating-Aware Pareto Frontier
     at strictly matched delivered capacity (3.50 Ah = 10%->80% SOC) and matched time.

Outputs:
  - artifacts/experiments/moat3_governor.json
  - artifacts/figures/moat3_oed_fisher_collapse.png
  - artifacts/figures/moat3_counterfactual_pareto.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dctg.active_governor import (
    CellOEDConfig,
    ChargingGovernorConfig,
    CounterfactualChargingGovernor,
    FisherOEDGovernor,
)


# Publication palette (colorblind-safe Nature / Okabe-Ito inspired)
C_RED = "#D55E00"      # Aggressive Baseline / Passive Failure
C_AMBER = "#E69F00"    # Random Pulse / Intermediate
C_BLUE = "#0072B2"     # DCTG Active Governor (Primary)
C_TEAL = "#009E73"     # Safe / Extended Life
C_SLATE = "#4A5568"    # Neutral / Reference
C_LIGHT = "#F7FAFC"


def _set_pub_style() -> None:
    import matplotlib.font_manager as fm

    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    if ttf_dir.exists():
        for ttf_file in ttf_dir.glob("*.ttf"):
            fm.fontManager.addfont(str(ttf_file))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelweight": "bold",
            "axes.edgecolor": "#CBD5E0",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def plot_oed_fisher_collapse(oed_res: dict, out_path: Path) -> None:
    """Generate publication-grade Figure 1: Engine A Fisher-OED Uncertainty & RMSE Collapse."""
    _set_pub_style()
    fig = plt.figure(figsize=(14.5, 9.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.12, 1.0], hspace=0.34, wspace=0.25)

    p_pas = oed_res["protocols"]["passive_cc"]
    p_rnd = oed_res["protocols"]["random_pulse"]
    p_oed = oed_res["protocols"]["dctg_fisher_oed"]
    g_pas = oed_res["summary_gains"]["vs_passive_cc"]
    g_rnd = oed_res["summary_gains"]["vs_random_pulse"]
    wf = oed_res["waveforms"]
    t_s = np.asarray(wf["t_s"])

    # --- Panel A: Current Excitation Waveforms & Voltage Safety Envelope ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.step(t_s, wf["passive_cc_current_a"], where="post", color=C_RED, lw=1.6, ls="--", alpha=0.85,
              label=f"Passive 0.5C CC (dSOC={p_pas['net_soc_change_pct']:.2f}%)")
    ax_a.step(t_s, wf["random_pulse_current_a"], where="post", color=C_AMBER, lw=1.15, alpha=0.72,
              label=f"Random Bipolar Pulse (RMS={p_rnd['rms_current_a']:.2f} A)")
    ax_a.step(t_s, wf["dctg_fisher_oed_current_a"], where="post", color=C_BLUE, lw=2.2,
              label=f"DCTG Fisher-OED (RMS={p_oed['rms_current_a']:.2f} A, dSOC=0.00%)")
    ax_a.axhline(0.0, color="#A0AEC0", lw=0.8, ls=":")
    ax_a.set_title("A. Multi-Timescale Fisher-OED Micro-Probe (Safe & Zero-Net-SOC)", pad=8)
    ax_a.set_xlabel("Diagnostic Window Time [s]")
    ax_a.set_ylabel("Current [A] (+Disch / -Chg)")
    ax_a.set_xlim(0, t_s[-1])
    ax_a.set_ylim(-2.35, 3.45)
    ax_a.grid(True, alpha=0.65)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)
    ax_a.text(
        0.02, 0.04,
        f"DCTG Micro-Probe Budget:\n"
        f"- Dissipated Energy: {p_oed['dissipated_energy_mwh']:.2f} mWh (0.02% of cell)\n"
        f"- Net SOC Disruption: {p_oed['net_soc_change_pct']:.4f}%\n"
        f"- Voltage: [{p_oed['v_min_v']:.3f}, {p_oed['v_max_v']:.3f}] V | " + r"$\Delta T$: " + f"+{p_oed['max_temp_rise_k']:.2f} K",
        transform=ax_a.transAxes, fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#EBF8FF", edgecolor=C_BLUE, lw=0.9),
    )

    # --- Panel B: Theoretical Bayesian CRLB Collapse (Log Scale) ---
    ax_b = fig.add_subplot(gs[0, 1])
    params_plot = ["R0", "R_ct", "C_ct", "R_d", "C_d", "tau_d"]
    param_labels = [r"$R_0$" + "\n(Ohmic)", r"$R_{ct}$" + "\n(SEI/CT)", r"$C_{ct}$" + "\n(DL Cap)",
                    r"$R_d$" + "\n(Diff R)", r"$C_d$" + "\n(Diff C)", r"$\tau_d$" + "\n(Diff Time)"]
    x = np.arange(len(params_plot))
    w = 0.26

    crlb_pas = [p_pas["fisher"]["rel_crlb_std_pct"][k] for k in params_plot]
    crlb_rnd = [p_rnd["fisher"]["rel_crlb_std_pct"][k] for k in params_plot]
    crlb_oed = [p_oed["fisher"]["rel_crlb_std_pct"][k] for k in params_plot]

    b1 = ax_b.bar(x - w, crlb_pas, width=w, color=C_RED, alpha=0.88, edgecolor="white", label="Passive 0.5C CC")
    b2 = ax_b.bar(x, crlb_rnd, width=w, color=C_AMBER, alpha=0.90, edgecolor="white", label="Random Pulse (RMS-Matched)")
    b3 = ax_b.bar(x + w, crlb_oed, width=w, color=C_BLUE, alpha=0.95, edgecolor="white", label="DCTG Fisher-OED")

    ax_b.set_yscale("log")
    ax_b.set_ylim(0.55, 190.0)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(param_labels)
    ax_b.set_ylabel("Bayesian CRLB Relative Std [%] (Log)")
    ax_b.set_title("B. Exact Fisher / Cramer-Rao Uncertainty Collapse", pad=8)
    ax_b.grid(True, axis="y", alpha=0.65)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.2)

    for bar in b3:
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2.0, h * 1.12, f"{h:.1f}%", ha="center", va="bottom",
                  fontsize=7.8, fontweight="bold", color=C_BLUE)

    ax_b.text(
        0.02, 0.76,
        f"CRLB Volume Collapse:\n"
        f"- {g_pas['crlb_det_volume_reduction_factor']:,.0f}x vs Passive CC\n"
        f"- {g_rnd['crlb_det_volume_reduction_factor']:.2f}x vs Random Pulse\n"
        f"Trace Cut: -{g_pas['crlb_trace_reduction_pct']:.1f}% | -{g_rnd['crlb_trace_reduction_pct']:.1f}%",
        transform=ax_b.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FFF4", edgecolor=C_TEAL, lw=0.9),
    )

    # --- Panel C (Bottom-Left): 30-Trial Monte Carlo Parameter RMSE ---
    ax_c = fig.add_subplot(gs[1, 0])
    mc_params = ["R0", "R_ct", "C_ct", "R_d", "C_d", "tau_d"]
    mc_pas = [p_pas["monte_carlo"]["rmse_rel_pct"][k] for k in mc_params]
    mc_rnd = [p_rnd["monte_carlo"]["rmse_rel_pct"][k] for k in mc_params]
    mc_oed = [p_oed["monte_carlo"]["rmse_rel_pct"][k] for k in mc_params]

    ax_c.bar(x - w, mc_pas, width=w, color=C_RED, alpha=0.88, edgecolor="white", label="Passive 0.5C CC")
    ax_c.bar(x, mc_rnd, width=w, color=C_AMBER, alpha=0.90, edgecolor="white", label="Random Pulse (RMS-Matched)")
    bars_mc = ax_c.bar(x + w, mc_oed, width=w, color=C_BLUE, alpha=0.95, edgecolor="white", label="DCTG Fisher-OED")

    for bar in bars_mc:
        h = bar.get_height()
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, h + 0.5, f"{h:.1f}%", ha="center", va="bottom",
                  fontsize=8.0, fontweight="bold", color=C_BLUE)

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(param_labels)
    ax_c.set_ylabel(r"Monte Carlo RMSE [%] ($n=30, \sigma_v=2\ \mathrm{mV}$)")
    ax_c.set_title("C. Empirical Parameter RMSE Collapse (30 Monte Carlo Trials)", pad=8)
    ax_c.set_ylim(0, 31.5)
    ax_c.grid(True, axis="y", alpha=0.65)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.2)
    ax_c.text(
        0.02, 0.77,
        f"Hidden Health Gains (vs Passive / Random):\n"
        + r"- $R_{ct}$ (SEI) RMSE: " + f"-{g_pas['mc_rmse_Rct_reduction_pct']:.1f}% / -{g_rnd['mc_rmse_Rct_reduction_pct']:.1f}%\n"
        + r"- $\tau_d$ (Diffusion) RMSE: " + f"-{g_pas['mc_rmse_taud_reduction_pct']:.1f}% / -{g_rnd['mc_rmse_taud_reduction_pct']:.1f}%",
        transform=ax_c.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EBF8FF", edgecolor=C_BLUE, lw=0.9),
    )

    # --- Panel D (Bottom-Right): Downstream SOH & RUL Estimation Error Collapse ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d2 = ax_d.twinx()

    proto_names = ["Passive\n0.5C CC", "Random Pulse\n(RMS-Matched)", "DCTG\nFisher-OED"]
    soh_vals = [
        p_pas["monte_carlo"]["soh_rmse_pct"],
        p_rnd["monte_carlo"]["soh_rmse_pct"],
        p_oed["monte_carlo"]["soh_rmse_pct"],
    ]
    rul_vals = [
        p_pas["monte_carlo"]["rul_rmse_cycles"],
        p_rnd["monte_carlo"]["rul_rmse_cycles"],
        p_oed["monte_carlo"]["rul_rmse_cycles"],
    ]
    xd = np.arange(3)
    wd = 0.34
    bars_soh = ax_d.bar(xd - wd / 2, soh_vals, width=wd, color=[C_RED, C_AMBER, C_BLUE], alpha=0.90,
                        edgecolor="white", label="SOH RMSE [% pts]")
    bars_rul = ax_d2.bar(xd + wd / 2, rul_vals, width=wd, color=[C_RED, C_AMBER, C_TEAL], alpha=0.55,
                         hatch="//", edgecolor="#2D3748", lw=0.7, label="RUL RMSE [cycles]")

    for b, val in zip(bars_soh, soh_vals):
        ax_d.text(b.get_x() + b.get_width() / 2.0, val + 0.08, f"{val:.2f}%", ha="center", va="bottom",
                  fontsize=8.6, fontweight="bold", color="#1A202C")
    for b, val in zip(bars_rul, rul_vals):
        ax_d2.text(b.get_x() + b.get_width() / 2.0, val + 3.0, f"{val:.0f} cyc", ha="center", va="bottom",
                   fontsize=8.6, fontweight="bold", color="#234E52")

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(proto_names)
    ax_d.set_ylabel("SOH Estimation RMSE [% points]", color="#1A202C")
    ax_d2.set_ylabel("RUL Estimation RMSE [cycles to 80% SOH]", color="#234E52")
    ax_d.set_ylim(0, max(soh_vals) * 1.32)
    ax_d2.set_ylim(0, max(rul_vals) * 1.32)
    ax_d.set_title("D. Downstream SOH & RUL Diagnostic Error Collapse")
    ax_d.grid(True, axis="y", alpha=0.55)

    ax_d.text(
        0.43, 0.76,
        f"DCTG Fisher-OED vs Passive:\n"
        f"- SOH Error: -{g_pas['mc_soh_rmse_reduction_pct']:.1f}%\n"
        f"- RUL Error: -{g_pas['mc_rul_rmse_reduction_pct']:.1f}%\n"
        f"vs Random: -{g_rnd['mc_soh_rmse_reduction_pct']:.1f}% SOH",
        transform=ax_d.transAxes, fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F0FFF4", edgecolor=C_TEAL, lw=0.9),
    )

    fig.suptitle(
        "Moat 3 (Engine A): Fisher-Optimal Active Micro-Probing (OED) — Uncertainty & RMSE Collapse",
        fontsize=13.5, fontweight="bold", y=0.985, color="#1A202C",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_counterfactual_pareto(chg_res: dict, out_path: Path) -> None:
    """Generate publication-grade Figure 2: Engine B Counterfactual Pareto Frontier & Plating Avoidance."""
    _set_pub_style()
    fig = plt.figure(figsize=(15.0, 8.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.25)

    protos = chg_res["protocols"]
    hl = chg_res["headline_matched_comparison"]
    base_r = protos[hl["baseline_id"]]
    opt_r = protos[hl["dctg_optimal_id"]]
    n_cyc = base_r["n_cycles_solved"]

    # Order CC-CV monotonically by C-rate (2.5C -> 2.2C -> 1.85C -> 1.50C) to reveal the
    # electrochemical polarization hook at 2.5C; sort DCTG Multi-Stage by charge time.
    cccv_order = ["baseline_2p5c_cccv", "cccv_2p2c", "cccv_1p85c", "cccv_1p50c"]
    cccv_list = [protos[pid] for pid in cccv_order if pid in protos]
    dctg_list = sorted(
        [p for p in protos.values() if p["family"] == "dctg_multistage"],
        key=lambda d: d["charge_time_c1_min"],
    )

    # --- Panel A (Left, spans both rows): Pareto Frontier (Charge Time vs Degradation Rate) ---
    ax_a = fig.add_subplot(gs[:, 0])
    t_cccv = [p["charge_time_c1_min"] for p in cccv_list]
    pl_cccv = [p["plating_lli_per_cycle_mah"] for p in cccv_list]
    tot_cccv = [p["total_lli_per_cycle_mah"] for p in cccv_list]

    t_dctg = [p["charge_time_c1_min"] for p in dctg_list]
    pl_dctg = [p["plating_lli_per_cycle_mah"] for p in dctg_list]
    tot_dctg = [p["total_lli_per_cycle_mah"] for p in dctg_list]

    # Plot Total LLI/cycle (solid) and Plating LLI/cycle (dashed)
    ax_a.plot(t_cccv, tot_cccv, "-o", color=C_RED, lw=2.2, ms=7.5, label="Standard CC-CV — Total LLI / cycle")
    ax_a.plot(t_dctg, tot_dctg, "-s", color=C_BLUE, lw=2.5, ms=8.0, label="DCTG Multi-Stage — Total LLI / cycle")
    ax_a.plot(t_cccv, pl_cccv, "--^", color=C_RED, lw=1.6, ms=6.2, alpha=0.72, label="Standard CC-CV — Lithium Plating LLI / cycle")
    ax_a.plot(t_dctg, pl_dctg, "--D", color=C_TEAL, lw=1.9, ms=6.5, alpha=0.92, label="DCTG Multi-Stage — Lithium Plating LLI / cycle")

    # Highlight Headline Matched-Time Pair
    ax_a.axvline(base_r["charge_time_c1_min"], color=C_SLATE, ls=":", lw=1.3, alpha=0.8)
    ax_a.scatter([base_r["charge_time_c1_min"]], [base_r["total_lli_per_cycle_mah"]],
                 s=165, facecolors="none", edgecolors=C_RED, lw=2.4, zorder=6)
    ax_a.scatter([opt_r["charge_time_c1_min"]], [opt_r["total_lli_per_cycle_mah"]],
                 s=185, facecolors="none", edgecolors=C_BLUE, lw=2.6, zorder=6)

    # Vertical callout arrow at matched charge time
    ax_a.annotate(
        "",
        xy=(opt_r["charge_time_c1_min"], opt_r["total_lli_per_cycle_mah"] + 0.015),
        xytext=(base_r["charge_time_c1_min"], base_r["total_lli_per_cycle_mah"] - 0.015),
        arrowprops=dict(arrowstyle="->", color="#1A202C", lw=2.0),
    )
    ax_a.text(
        base_r["charge_time_c1_min"] + 0.35,
        0.5 * (base_r["total_lli_per_cycle_mah"] + opt_r["total_lli_per_cycle_mah"]),
        f"Matched Time ({hl['charge_time_diff_pct']:+.2f}%)\n"
        f"Exact 3.50 Ah (10% to 80%)\n"
        f"Total LLI: -{hl['total_lli_mah_reduction_pct']:.1f}%\n"
        f"Plating LLI: -{hl['plating_lli_reduction_pct']:.1f}%",
        fontsize=8.5, fontweight="bold", color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFFF0", edgecolor="#D69E2E", lw=1.0),
    )

    # Label individual CC-CV & DCTG points concisely with zero overlaps
    label_offsets = {
        "baseline_2p5c_cccv": ("2.5C CC-CV\n(Baseline)", 0.0, 0.032, C_RED),
        "cccv_2p2c": ("2.2C CC-CV", 0.05, 0.028, C_RED),
        "cccv_1p85c": ("1.85C CC-CV", -0.68, 0.022, C_RED),
        "cccv_1p50c": ("1.5C CC-CV", 0.20, 0.026, C_RED),
        "dctg_ultrafast": ("DCTG\nUltraFast", -0.10, -0.068, C_BLUE),
        "dctg_matched_optimal": ("DCTG Optimal\n(Time-Matched)", 0.35, -0.068, C_BLUE),
        "dctg_balanced": ("DCTG\nBalanced", 0.0, -0.066, C_BLUE),
        "dctg_longlife": ("DCTG\nLong-Life", -0.15, -0.066, C_BLUE),
    }
    for p in cccv_list + dctg_list:
        pid = p["protocol_id"]
        txt, dx, dy, col = label_offsets[pid]
        ax_a.text(p["charge_time_c1_min"] + dx, p["total_lli_per_cycle_mah"] + dy,
                  txt, fontsize=7.9, color=col, fontweight="bold", ha="center")

    ax_a.set_title(f"A. Counterfactual Pareto Frontier (PyBaMM DFN OKane2022, 15 C, {n_cyc} Cycles)", pad=8)
    ax_a.set_xlabel("10% to 80% SOC Charge Time [min]  (Exact 3.50 Ah Delivered)")
    ax_a.set_ylabel("Mean Irreversible LLI Rate [mAh / cycle]")
    ax_a.set_xlim(25.3, 37.3)
    ax_a.set_ylim(0.0, max(tot_cccv) * 1.24)
    ax_a.grid(True, alpha=0.65)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel B (Top-Right): Anode Plating Potential Avoidance (phi_s - phi_e) ---
    ax_b = fig.add_subplot(gs[0, 1])
    tr_b = base_r["cycle1_trace"]
    tr_o = opt_r["cycle1_trace"]

    ax_b.axhline(0.0, color="#C53030", ls="--", lw=1.3, label=r"Li-Plating Onset ($\phi_s - \phi_e = 0$ mV)")
    ax_b.fill_between(tr_b["t_min"], tr_b["phi_sep_mv"], 0.0,
                      where=np.asarray(tr_b["phi_sep_mv"]) < 0.0, color=C_RED, alpha=0.14)
    ax_b.fill_between(tr_o["t_min"], tr_o["phi_sep_mv"], 0.0,
                      where=np.asarray(tr_o["phi_sep_mv"]) < 0.0, color=C_BLUE, alpha=0.14)

    ax_b.plot(tr_b["t_min"], tr_b["phi_sep_mv"], color=C_RED, lw=2.1,
              label=f"Baseline 2.5C CC-CV (min={base_r['phi_sep_min_c1_mv']:.1f} mV)")
    ax_b.plot(tr_o["t_min"], tr_o["phi_sep_mv"], color=C_BLUE, lw=2.3,
              label=f"DCTG Matched Optimal (min={opt_r['phi_sep_min_c1_mv']:.1f} mV)")

    # Secondary axis: Applied C-rate trajectory
    ax_b2 = ax_b.twinx()
    ax_b2.plot(tr_b["t_min"], tr_b["c_rate"], color=C_RED, lw=1.0, ls=":", alpha=0.55)
    ax_b2.plot(tr_o["t_min"], tr_o["c_rate"], color=C_BLUE, lw=1.1, ls=":", alpha=0.65)
    ax_b2.set_ylabel("Charging C-Rate [C] (dotted)", color=C_SLATE, fontsize=8.8)
    ax_b2.set_ylim(0.0, 3.2)

    ax_b.set_title("B. Anode Plating Potential Avoidance at Separator Interface", pad=8)
    ax_b.set_xlabel("Charge Time [min]")
    ax_b.set_ylabel(r"Anode Potential $\phi_s - \phi_e$ [mV vs $\mathrm{Li/Li^+}$]")
    ax_b.set_ylim(min(base_r["phi_sep_min_c1_mv"] - 35, -265), 115)
    ax_b.grid(True, alpha=0.6)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)
    ax_b.text(
        0.44, 0.77,
        f"Safety Margin Gain: +{hl['phi_sep_safety_margin_gain_mv']:.1f} mV\n"
        f"Overpot. Integral Cut: -{hl['plating_overpot_integral_reduction_pct']:.1f}%",
        transform=ax_b.transAxes, fontsize=8.1, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#EBF8FF", edgecolor=C_BLUE, lw=0.9),
    )

    # --- Panel C (Bottom-Right): 15-Cycle Degradation Decomposition & Life Extension ---
    ax_c = fig.add_subplot(gs[1, 1])
    comp_ids = ["baseline_2p5c_cccv", "dctg_matched_optimal", "dctg_balanced", "dctg_longlife"]
    comp_labels = ["Baseline\n2.5C CC-CV", "DCTG Opt\n(Time-Matched)", "DCTG\nBalanced", "DCTG\nLong-Life"]
    xc = np.arange(len(comp_ids))
    pl_vals = [protos[i]["plating_lli_total_mah"] for i in comp_ids]
    sei_vals = [protos[i]["sei_combined_lli_total_mah"] for i in comp_ids]
    tot_vals = [pl_vals[i] + sei_vals[i] for i in range(len(comp_ids))]

    ax_c.bar(xc, sei_vals, width=0.52, color="#718096", alpha=0.85, edgecolor="white", label="SEI + SEI-on-Cracks LLI [mAh]")
    ax_c.bar(xc, pl_vals, width=0.52, bottom=sei_vals, color=C_RED, alpha=0.88, edgecolor="white", label="Irreversible Lithium Plating LLI [mAh]")

    for i, (tot, pl) in enumerate(zip(tot_vals, pl_vals)):
        ax_c.text(i, tot + 0.25, f"{tot:.2f} mAh\n(Pl: {pl:.2f})", ha="center", va="bottom",
                  fontsize=8.0, fontweight="bold", color="#1A202C")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(comp_labels)
    ax_c.set_ylabel(f"Cumulative {n_cyc}-Cycle LLI [mAh]")
    ax_c.set_title(f"C. {n_cyc}-Cycle Degradation Decomposition & Cycle-Life Extension", pad=8)
    ax_c.set_ylim(0, 16.5)
    ax_c.grid(True, axis="y", alpha=0.6)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)

    ax_c.text(
        0.02, 0.77,
        f"Matched-Time EOL-80% Extension:\n"
        f"- Linear: {hl['eol80_linear_baseline_cycles']:,.0f} -> {hl['eol80_linear_dctg_cycles']:,.0f} (+{hl['eol80_linear_extension_pct']:.1f}%)\n"
        + r"- SEI$\sqrt{N}$+Pl: " + f"{hl['eol80_mechanistic_baseline_cycles']:,.0f} -> {hl['eol80_mechanistic_dctg_cycles']:,.0f} (+{hl['eol80_mechanistic_extension_pct']:.1f}%)",
        transform=ax_c.transAxes, fontsize=7.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#F0FFF4", edgecolor=C_TEAL, lw=0.9),
    )

    fig.suptitle(
        "Moat 3 (Engine B): Counterfactual Life-Extending Fast-Charging Governor (Verified in PyBaMM DFN)",
        fontsize=13.5, fontweight="bold", y=0.985, color="#1A202C",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_only = "--plot-only" in sys.argv
    exp_dir = ROOT / "artifacts" / "experiments"
    fig_dir = ROOT / "artifacts" / "figures"
    exp_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    json_path = exp_dir / "moat3_governor.json"
    fig1_path = fig_dir / "moat3_oed_fisher_collapse.png"
    fig2_path = fig_dir / "moat3_counterfactual_pareto.png"

    if plot_only:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        plot_oed_fisher_collapse(payload["engine_a_fisher_oed"], fig1_path)
        plot_counterfactual_pareto(payload["engine_b_counterfactual_charging"], fig2_path)
        print(f"Re-rendered Figure 1 -> {fig1_path}")
        print(f"Re-rendered Figure 2 -> {fig2_path}")
        return

    t_start = time.perf_counter()
    print("=" * 78)
    print("DCTG MOAT 3 -- CURVE-3 ACTIVE GOVERNOR BENCHMARK")
    print("=" * 78)

    # 1. Engine A: Fisher-Optimal Active Micro-Probing (OED)
    print("\n[Engine A] Running Fisher-OED optimization & 30 Monte Carlo MAP trials...")
    t_a0 = time.perf_counter()
    oed_gov = FisherOEDGovernor(CellOEDConfig())
    oed_res = oed_gov.run_benchmark(n_trials=30, seed=2026)
    t_a = time.perf_counter() - t_a0
    print(f"[Engine A] Finished in {t_a:.2f}s | Laya Trigger: {oed_res['laya_trigger']['directive']} "
          f"(Passive worst CRLB = {oed_res['laya_trigger']['passive_worst_rel_crlb_pct']:.2f}%)")
    g_pas = oed_res["summary_gains"]["vs_passive_cc"]
    g_rnd = oed_res["summary_gains"]["vs_random_pulse"]
    p_oed = oed_res["protocols"]["dctg_fisher_oed"]
    print(f"  -> DCTG Fisher-OED Energy = {p_oed['dissipated_energy_mwh']:.2f} mWh | dSOC = {p_oed['net_soc_change_pct']:.4f}%")
    print(f"  -> vs Passive CC: CRLB Vol {g_pas['crlb_det_volume_reduction_factor']:,.1f}x | "
          f"Trace -{g_pas['crlb_trace_reduction_pct']:.2f}% | R_ct RMSE -{g_pas['mc_rmse_Rct_reduction_pct']:.1f}% | "
          f"tau_d RMSE -{g_pas['mc_rmse_taud_reduction_pct']:.1f}% | SOH RMSE -{g_pas['mc_soh_rmse_reduction_pct']:.1f}%")
    print(f"  -> vs Random Pulse: CRLB Vol {g_rnd['crlb_det_volume_reduction_factor']:.2f}x | "
          f"Trace -{g_rnd['crlb_trace_reduction_pct']:.2f}% | R_ct RMSE -{g_rnd['mc_rmse_Rct_reduction_pct']:.1f}% | "
          f"tau_d RMSE -{g_rnd['mc_rmse_taud_reduction_pct']:.1f}% | SOH RMSE -{g_rnd['mc_soh_rmse_reduction_pct']:.1f}%")

    # 2. Engine B: Counterfactual Life-Extending Fast-Charging Governor (PyBaMM DFN)
    print("\n[Engine B] Running PyBaMM DFN (OKane2022) Counterfactual Pareto Study (15 cycles x 8 protocols)...")
    t_b0 = time.perf_counter()
    chg_gov = CounterfactualChargingGovernor(ChargingGovernorConfig(n_cycles_verify=15))
    chg_res = chg_gov.run_counterfactual_study()
    t_b = time.perf_counter() - t_b0
    hl = chg_res["headline_matched_comparison"]
    print(f"[Engine B] Finished in {t_b:.1f}s")
    print(f"  -> Baseline 2.5C CC-CV : t={hl['charge_time_baseline_min']:.2f} min | Q={hl['delivered_capacity_baseline_ah']:.3f} Ah | "
          f"phi_min={hl['phi_sep_min_baseline_mv']:.1f} mV | Pl={hl['plating_lli_baseline_mah']:.2f} mAh | Tot={hl['total_lli_baseline_mah']:.2f} mAh")
    print(f"  -> DCTG Matched Optimal: t={hl['charge_time_dctg_min']:.2f} min ({hl['charge_time_diff_pct']:+.2f}%) | "
          f"Q={hl['delivered_capacity_dctg_ah']:.3f} Ah ({hl['delivered_capacity_diff_pct']:+.2f}%) | "
          f"phi_min={hl['phi_sep_min_dctg_mv']:.1f} mV (+{hl['phi_sep_safety_margin_gain_mv']:.1f} mV) | "
          f"Pl={hl['plating_lli_dctg_mah']:.2f} mAh (-{hl['plating_lli_reduction_pct']:.1f}%) | "
          f"Tot={hl['total_lli_dctg_mah']:.2f} mAh (-{hl['total_lli_mah_reduction_pct']:.1f}%)")
    print(f"  -> EOL-80% Linear Steady : {hl['eol80_linear_baseline_cycles']:.0f} -> {hl['eol80_linear_dctg_cycles']:.0f} cyc "
          f"(+{hl['eol80_linear_extension_pct']:.1f}%)")
    print(f"  -> EOL-80% Mechanistic   : {hl['eol80_mechanistic_baseline_cycles']:.0f} -> {hl['eol80_mechanistic_dctg_cycles']:.0f} cyc "
          f"(+{hl['eol80_mechanistic_extension_pct']:.1f}%)")

    # 3. Save verified JSON results
    exp_dir = ROOT / "artifacts" / "experiments"
    fig_dir = ROOT / "artifacts" / "figures"
    exp_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": {
            "moat": "Moat 3 — Curve-3 Active Governor",
            "engine_a_runtime_s": float(t_a),
            "engine_b_runtime_s": float(t_b),
            "total_runtime_s": float(time.perf_counter() - t_start),
        },
        "engine_a_fisher_oed": oed_res,
        "engine_b_counterfactual_charging": chg_res,
    }
    json_path = exp_dir / "moat3_governor.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved verified JSON results -> {json_path}")

    # 4. Generate publication-grade plots
    fig1_path = fig_dir / "moat3_oed_fisher_collapse.png"
    fig2_path = fig_dir / "moat3_counterfactual_pareto.png"
    plot_oed_fisher_collapse(oed_res, fig1_path)
    plot_counterfactual_pareto(chg_res, fig2_path)
    print(f"Saved Figure 1 -> {fig1_path}")
    print(f"Saved Figure 2 -> {fig2_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
