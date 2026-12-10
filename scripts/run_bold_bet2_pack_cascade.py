"""
BOLD BET #2 Runner & Publication Figure Generator:
384-Cell (96s4p) Heterogeneous EV Pack Aging Cascade, Active Causal Pack Governor
& Early Internal Micro-Short Fault Isolation.

Outputs:
  - artifacts/experiments/bold_bet2_pack_cascade.json
  - artifacts/figures/bold_bet2_pack_cascade.png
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

from dctg.pack_cascade_engine import (
    PackConfig,
    _kirchhoff_brick_step,
    extract_lakehouse_pack_priors,
    nmc_ocv,
    run_400cycle_pack_comparison,
    run_microshort_fault_benchmark,
)

# Publication palette (colorblind-safe Okabe-Ito / Nature Energy)
C_RED = "#D55E00"      # Passive Unbalanced BMS / Standard Threshold Failure
C_AMBER = "#E69F00"    # Standard Passive Bleed BMS
C_BLUE = "#0072B2"     # DCTG Causal Pack Governor / Isolator
C_TEAL = "#009E73"     # Safe / Lead-Time Advantage
C_PURPLE = "#CC79A7"   # Secondary metric (Cutoff Gap)
C_SLATE = "#334155"    # Neutral reference
C_GRAY = "#94A3B8"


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
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.labelweight": "bold",
            "axes.edgecolor": "#CBD5E0",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.3,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def verify_kirchhoff_invariants() -> dict:
    """Verify exact Kirchhoff parallel current conservation across 96s4p bricks."""
    rng = np.random.default_rng(12345)
    soc = rng.uniform(0.15, 0.90, size=(96, 4))
    u = nmc_ocv(soc)
    r = rng.uniform(0.0018, 0.0042, size=(96, 4))
    i_pack = rng.uniform(-380.0, 320.0, size=(96,))
    v_brick, i_cell = _kirchhoff_brick_step(u, r, i_pack)
    kcl_err = float(np.max(np.abs(np.sum(i_cell, axis=1) - i_pack)))
    kvl_err = float(np.max(np.abs((u - i_cell * r) - v_brick[:, None])))
    return {
        "max_kcl_error_a": kcl_err,
        "max_kvl_error_v": kvl_err,
        "passed": bool(kcl_err < 1e-11 and kvl_err < 1e-12),
    }


def generate_4panel_figure(payload: dict, out_path: Path) -> None:
    """
    Generate publication-grade 4-panel figure:
      Panel A: 400-cycle 96s4p Pack Usable Energy [kWh] & SOH [%] across 3 policies
      Panel B: 2D Spatial Thermal & Degradation Heatmaps (384 cells: 16x24) Passive vs DCTG
      Panel C: Parallel-Brick Current Hogging & Weakest-Brick Cutoff Gap evolution
      Panel D: Nascent Micro-Short Early Warning inside 384-Cell Pack (20-trial benchmark)
    """
    _set_pub_style()
    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)

    # Outer 2x2 grid with generous spacing so titles, colorbars, and twin axes never collide
    outer_gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.05, 1.0],
        width_ratios=[1.05, 1.12],
        hspace=0.36,
        wspace=0.28,
        left=0.055,
        right=0.955,
        top=0.878,
        bottom=0.062,
    )

    aging = payload["pack_aging_400c"]
    mc = aging["mc_summary"]
    gains_pas = aging["gains"]["vs_passive_unbalanced"]
    gains_std = aging["gains"]["vs_standard_passive_bleed"]
    trajs = aging["representative_trajectories"]
    spatial = aging["representative_spatial_final"]
    fault = payload["microshort_fault_isolation"]
    fsum = fault["summary"]
    ftrace = fault["representative_trial_trace"]
    priors = payload["empirical_lakehouse_priors"]

    # Super-title
    fig.suptitle(
        "BOLD BET #2: 384-Cell (96s4p, ~75 kWh) Coupled Electro-Thermal EV Pack Aging Cascade & Micro-Short Isolation",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.972,
    )
    fig.text(
        0.5,
        0.942,
        (
            f"Grounded in {priors['n_lakehouse_cells']}-Cell Real Lakehouse "
            f"(Cap CV={priors['q_init_cv']*100:.2f}%, DCIR CV={priors['dcir_init_cv']*100:.1f}%, "
            f"Fade CV={priors['fade_rate_cv']*100:.1f}%, Ea={priors['ea_sei_j_mol']/1000:.1f} kJ/mol)  |  "
            f"5-Seed Monte Carlo + 20 Fault / 20 Null Trials"
        ),
        ha="center",
        fontsize=9.4,
        color="#475569",
    )

    # =========================================================================
    # PANEL A: 400-Cycle 96s4p Pack Usable Energy [kWh] & Pack SOH [%]
    # =========================================================================
    ax_a = fig.add_subplot(outer_gs[0, 0])
    cyc = np.asarray(trajs["passive_unbalanced_bms"]["cycle"])
    e_pas = np.asarray(trajs["passive_unbalanced_bms"]["usable_energy_kwh"])
    e_std = np.asarray(trajs["standard_passive_bleed"]["usable_energy_kwh"])
    e_gov = np.asarray(trajs["dctg_causal_governor"]["usable_energy_kwh"])
    e0_ref = float(e_gov[0])

    ax_a.plot(cyc, e_pas, color=C_RED, lw=2.2, ls="--",
              label=f"Passive Unbalanced BMS (EOL80: {mc['passive_unbalanced_bms']['eol80_cycle_est']['mean']:.0f}±{mc['passive_unbalanced_bms']['eol80_cycle_est']['std']:.0f} cyc)")
    ax_a.plot(cyc, e_std, color=C_AMBER, lw=2.2, ls="-.",
              label=f"Standard Top-Bleed BMS (EOL80: {mc['standard_passive_bleed']['eol80_cycle_est']['mean']:.0f}±{mc['standard_passive_bleed']['eol80_cycle_est']['std']:.0f} cyc)")
    ax_a.plot(cyc, e_gov, color=C_BLUE, lw=2.7,
              label=f"DCTG Causal Pack Governor (EOL80: {mc['dctg_causal_governor']['eol80_cycle_est']['mean']:.0f}±{mc['dctg_causal_governor']['eol80_cycle_est']['std']:.0f} cyc)")

    # Shaded energy gain region (DCTG vs Standard Bleed)
    ax_a.fill_between(cyc, e_std, e_gov, where=(e_gov >= e_std), color=C_BLUE, alpha=0.10)

    # 80% EOL reference line
    e_eol80 = 0.80 * e0_ref
    ax_a.axhline(e_eol80, color=C_SLATE, lw=1.1, ls=":", alpha=0.85)
    ax_a.text(8, e_eol80 + 0.9, "80% EOL Threshold", fontsize=8.3, fontweight="bold", color=C_SLATE)

    # Vertical markers at exact representative-seed EOL80 crossings (dots sit dead-on each curve!)
    for policy_k, col_k, arr_e in [
        ("passive_unbalanced_bms", C_RED, e_pas),
        ("standard_passive_bleed", C_AMBER, e_std),
        ("dctg_causal_governor", C_BLUE, e_gov),
    ]:
        e0_p = float(arr_e[0])
        cross_idx = np.where(arr_e <= 0.80 * e0_p)[0]
        if len(cross_idx) > 0:
            eol_c = float(cyc[int(cross_idx[0])])
            eol_y = float(arr_e[int(cross_idx[0])])
            ax_a.vlines(eol_c, 24.0, eol_y, color=col_k, lw=1.0, ls=":", alpha=0.72)
            ax_a.scatter([eol_c], [eol_y], color=col_k, s=38, zorder=6, edgecolor="white", lw=0.8)

    # Secondary right axis for Pack SOH [%]
    ax_a_r = ax_a.twinx()
    ymin_a, ymax_a = 24.0, 74.0
    ax_a.set_ylim(ymin_a, ymax_a)
    ax_a_r.set_ylim(100.0 * ymin_a / e0_ref, 100.0 * ymax_a / e0_ref)
    ax_a_r.set_ylabel("Pack Usable SOH [%]", color=C_SLATE, fontsize=9.3, fontweight="bold")
    ax_a_r.tick_params(axis="y", colors=C_SLATE, labelsize=8.5)
    ax_a_r.spines["top"].set_visible(False)

    # Compact summary callout box placed cleanly in bottom-left open space
    box_a = (
        f"5-Seed Monte Carlo Gains (DCTG Governor):\n"
        f"• vs Passive: +{gains_pas['eol80_cycle_gain']:.0f} cyc (+{gains_pas['eol80_pct_gain']:.1f}%), "
        f"+{gains_pas['lifetime_eol80_kwh_gain']/1000:.2f} MWh to EOL80\n"
        f"• vs Bleed:   +{gains_std['eol80_cycle_gain']:.0f} cyc (+{gains_std['eol80_pct_gain']:.1f}%), "
        f"+{gains_std['lifetime_eol80_kwh_gain']/1000:.2f} MWh to EOL80\n"
        f"• Cycle-400 Usable Energy: {mc['dctg_causal_governor']['final_usable_kwh']['mean']:.1f} vs "
        f"{mc['standard_passive_bleed']['final_usable_kwh']['mean']:.1f} kWh"
    )
    ax_a.text(
        0.025, 0.04, box_a,
        transform=ax_a.transAxes,
        fontsize=8.0,
        va="bottom",
        ha="left",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor=C_BLUE, lw=1.0, alpha=0.95),
    )

    ax_a.set_title("A. 400-Cycle 96s4p Pack Usable Energy & EOL-80% Extension", loc="left", pad=8)
    ax_a.set_xlabel("EV Fast-Charge / Drive Cycle Number")
    ax_a.set_ylabel("Pack Usable Discharge Energy [kWh]")
    ax_a.set_xlim(0, 405)
    ax_a.grid(True, alpha=0.55)
    ax_a.spines["top"].set_visible(False)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E0")

    # =========================================================================
    # PANEL B: 2D Spatial Thermal & Degradation Heatmaps (16x24 = 384 Cells)
    # =========================================================================
    sub_b = gridspec.GridSpecFromSubplotSpec(
        2, 3,
        subplot_spec=outer_gs[0, 1],
        width_ratios=[1.0, 1.0, 0.055],
        height_ratios=[1.0, 1.0],
        hspace=0.46,
        wspace=0.14,
    )

    t_pas_2d = np.asarray(spatial["passive_unbalanced_bms"]["t_peak_2d_c"])
    t_gov_2d = np.asarray(spatial["dctg_causal_governor"]["t_peak_2d_c"])
    s_pas_2d = np.asarray(spatial["passive_unbalanced_bms"]["soh_2d_pct"])
    s_gov_2d = np.asarray(spatial["dctg_causal_governor"]["soh_2d_pct"])

    t_vmin = min(float(np.min(t_pas_2d)), float(np.min(t_gov_2d)))
    t_vmax = max(float(np.max(t_pas_2d)), float(np.max(t_gov_2d)))
    s_vmin = min(float(np.min(s_pas_2d)), float(np.min(s_gov_2d)))
    s_vmax = max(float(np.max(s_pas_2d)), float(np.max(s_gov_2d)))

    ax_b1 = fig.add_subplot(sub_b[0, 0])
    im_t1 = ax_b1.imshow(t_pas_2d, cmap="inferno", vmin=t_vmin, vmax=t_vmax, aspect="auto", origin="lower")
    ax_b1.set_title(
        f"B1. Passive BMS Peak Temp (Cyc 400)\nMax={np.max(t_pas_2d):.1f}°C, ΔT={np.max(t_pas_2d)-np.min(t_pas_2d):.1f}°C",
        fontsize=9.3, fontweight="bold", pad=5,
    )
    ax_b1.set_ylabel("Row (16 cells)", fontsize=8.5)
    ax_b1.set_xticks([0, 7, 15, 23])
    ax_b1.set_yticks([0, 7, 15])

    ax_b2 = fig.add_subplot(sub_b[0, 1])
    im_t2 = ax_b2.imshow(t_gov_2d, cmap="inferno", vmin=t_vmin, vmax=t_vmax, aspect="auto", origin="lower")
    ax_b2.set_title(
        f"B2. DCTG Governor Peak Temp (Cyc 400)\nMax={np.max(t_gov_2d):.1f}°C, ΔT={np.max(t_gov_2d)-np.min(t_gov_2d):.1f}°C",
        fontsize=9.3, fontweight="bold", pad=5, color=C_BLUE,
    )
    ax_b2.set_xticks([0, 7, 15, 23])
    ax_b2.set_yticks([0, 7, 15])
    ax_b2.set_yticklabels([])

    cax_t = fig.add_subplot(sub_b[0, 2])
    cb_t = fig.colorbar(im_t2, cax=cax_t)
    cb_t.set_label("Peak T [°C]", fontsize=8.4, fontweight="bold")
    cb_t.ax.tick_params(labelsize=8.0)

    ax_b3 = fig.add_subplot(sub_b[1, 0])
    im_s1 = ax_b3.imshow(s_pas_2d, cmap="viridis", vmin=s_vmin, vmax=s_vmax, aspect="auto", origin="lower")
    ax_b3.set_title(
        f"B3. Passive BMS Cell SOH (384 Cells)\nMin={np.min(s_pas_2d):.1f}%, Mean={np.mean(s_pas_2d):.1f}%",
        fontsize=9.3, fontweight="bold", pad=5,
    )
    ax_b3.set_xlabel("Column (24 cells = 12 bricks × 2p)", fontsize=8.5)
    ax_b3.set_ylabel("Row (16 cells)", fontsize=8.5)
    ax_b3.set_xticks([0, 7, 15, 23])
    ax_b3.set_yticks([0, 7, 15])

    ax_b4 = fig.add_subplot(sub_b[1, 1])
    im_s2 = ax_b4.imshow(s_gov_2d, cmap="viridis", vmin=s_vmin, vmax=s_vmax, aspect="auto", origin="lower")
    ax_b4.set_title(
        f"B4. DCTG Governor Cell SOH (384 Cells)\nMin={np.min(s_gov_2d):.1f}%, Mean={np.mean(s_gov_2d):.1f}%",
        fontsize=9.3, fontweight="bold", pad=5, color=C_BLUE,
    )
    ax_b4.set_xlabel("Column (24 cells = 12 bricks × 2p)", fontsize=8.5)
    ax_b4.set_xticks([0, 7, 15, 23])
    ax_b4.set_yticks([0, 7, 15])
    ax_b4.set_yticklabels([])

    cax_s = fig.add_subplot(sub_b[1, 2])
    cb_s = fig.colorbar(im_s2, cax=cax_s)
    cb_s.set_label("Cell SOH [%]", fontsize=8.4, fontweight="bold")
    cb_s.ax.tick_params(labelsize=8.0)

    # =========================================================================
    # PANEL C: Parallel Current Hogging & Weakest-Brick Cutoff Gap Evolution
    # =========================================================================
    sub_c = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=outer_gs[1, 0],
        height_ratios=[1.0, 1.0],
        hspace=0.34,
    )

    ax_c1 = fig.add_subplot(sub_c[0, 0])
    for pol, col, ls, lbl in [
        ("passive_unbalanced_bms", C_RED, "--", "Passive BMS"),
        ("standard_passive_bleed", C_AMBER, "-.", "Standard Bleed"),
        ("dctg_causal_governor", C_BLUE, "-", "DCTG Governor"),
    ]:
        h_max = np.asarray(trajs[pol]["hog_ratio_max"])
        h_p95 = np.asarray(trajs[pol]["hog_ratio_p95"])
        ax_c1.plot(cyc, h_max, color=col, lw=2.0, ls=ls, label=f"{lbl} (Max)")
        ax_c1.fill_between(cyc, h_p95, h_max, color=col, alpha=0.08)

    ax_c1.axhline(1.0, color=C_GRAY, lw=1.0, ls=":")
    ax_c1.set_title("C. Parallel-Brick Current Hogging & Weakest-Brick Cutoff Starvation", loc="left", pad=7)
    ax_c1.set_ylabel("Max Current Hog\n$I_{cell}/\\bar{I}_{brick}$ [×]", fontsize=9.0)
    ax_c1.set_xlim(0, 405)
    ax_c1.set_ylim(0.97, 1.56)
    ax_c1.grid(True, alpha=0.55)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    ax_c1.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.9)
    ax_c1.set_xticklabels([])

    ax_c2 = fig.add_subplot(sub_c[1, 0])
    for pol, col, ls, lbl in [
        ("passive_unbalanced_bms", C_RED, "--", f"Passive (Cyc400: {mc['passive_unbalanced_bms']['final_cutoff_gap_pct']['mean']:.1f}%)"),
        ("standard_passive_bleed", C_AMBER, "-.", f"Bleed (Cyc400: {mc['standard_passive_bleed']['final_cutoff_gap_pct']['mean']:.1f}%)"),
        ("dctg_causal_governor", C_BLUE, "-", f"DCTG (Cyc400: {mc['dctg_causal_governor']['final_cutoff_gap_pct']['mean']:.1f}%)"),
    ]:
        gap = np.asarray(trajs[pol]["weakest_brick_cutoff_gap_pct"])
        ax_c2.plot(cyc, gap, color=col, lw=2.1, ls=ls, label=lbl)

    ax_c2.set_xlabel("EV Fast-Charge / Drive Cycle Number")
    ax_c2.set_ylabel("Weakest-Brick\nCutoff Gap [% SOC]", fontsize=9.0)
    ax_c2.set_xlim(0, 405)
    ax_c2.set_ylim(bottom=0)
    ax_c2.grid(True, alpha=0.55)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    ax_c2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    # =========================================================================
    # PANEL D: Nascent Micro-Short Early Detection inside 384-Cell Pack
    # =========================================================================
    sub_d = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=outer_gs[1, 1],
        height_ratios=[1.25, 0.78],
        hspace=0.40,
    )

    ax_d1 = fig.add_subplot(sub_d[0, 0])
    steps = np.asarray(ftrace["step"])
    cusum_f = np.asarray(ftrace["dctg_cusum_fault_brick"])
    cusum_h = np.asarray(ftrace["dctg_cusum_max_healthy_brick"])
    dt_f = np.asarray(ftrace["fault_cell_dt_c"])
    r_sc = np.asarray(ftrace["r_short_ohm"])

    cusum_thr = float(fsum["thresholds"]["dctg_cusum_threshold"])
    dt_thr = float(fsum["thresholds"]["std_bms_dt_c"])

    # Clip extreme CUSUM visual axis so threshold crossing is super sharp & readable
    cusum_cap = 65.0
    l1, = ax_d1.plot(steps, np.minimum(cusum_f, cusum_cap), color=C_BLUE, lw=2.4, label="DCTG Causal CUSUM (Fault Brick)")
    l2, = ax_d1.plot(steps, cusum_h, color=C_GRAY, lw=1.4, ls="--", label="DCTG CUSUM (Max of 95 Healthy Bricks)")
    l3 = ax_d1.axhline(cusum_thr, color=C_BLUE, lw=1.1, ls=":", alpha=0.85)
    ax_d1.set_ylim(0, cusum_cap * 1.06)
    ax_d1.set_ylabel("DCTG CUSUM Score", color=C_BLUE, fontsize=9.0, fontweight="bold")
    ax_d1.tick_params(axis="y", colors=C_BLUE)

    ax_d1_r = ax_d1.twinx()
    l4, = ax_d1_r.plot(steps, dt_f, color=C_RED, lw=2.0, ls="-.", label="Local Cell ΔT [°C] (Std BMS Sensor)")
    ax_d1_r.axhline(dt_thr, color=C_RED, lw=1.1, ls=":", alpha=0.85)
    ax_d1_r.set_ylim(0, max(22.0, float(np.max(dt_f)) * 1.12))
    ax_d1_r.set_ylabel("Fault Cell ΔT [°C]", color=C_RED, fontsize=9.0, fontweight="bold")
    ax_d1_r.tick_params(axis="y", colors=C_RED)
    ax_d1_r.spines["top"].set_visible(False)

    # Mark exact Trial-0 alarm cycles + shaded lead-time window
    t0_dctg = fault["fault_trials"][0]["dctg_alarm_cycle_post_onset"]
    t0_std = fault["fault_trials"][0]["std_bms_alarm_cycle_post_onset"]
    if t0_dctg is not None and t0_std is not None:
        ax_d1.axvspan(t0_dctg, t0_std, color=C_TEAL, alpha=0.13)
        ax_d1.axvline(t0_dctg, color=C_BLUE, lw=1.3, ls="--")
        ax_d1.axvline(t0_std, color=C_RED, lw=1.3, ls="--")
        mid_x = 0.5 * (t0_dctg + t0_std)
        ax_d1.annotate(
            f"Lead Time\n+{t0_std - t0_dctg} cycles",
            xy=(mid_x, cusum_cap * 0.62),
            ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.9),
        )

    ax_d1.set_title("D. Nascent Micro-Short Early Isolation in 384-Cell Pack ($R_{short}: 500\\Omega \\to 4\\Omega$)", loc="left", pad=7)
    ax_d1.set_xlabel("Cycles Post Micro-Short Onset (R_short drops 500Ω → 20Ω over 40 cyc → 4Ω)", fontsize=8.6)
    ax_d1.set_xlim(0, len(steps) - 1)
    ax_d1.grid(True, alpha=0.45)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.legend(handles=[l1, l2, l4], loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # Bottom sub-panel D2: 20-Trial Alarm Cycle Distribution (DCTG vs Standard BMS) + Metrics Box
    ax_d2 = fig.add_subplot(sub_d[1, 0])
    dctg_c = [t["dctg_alarm_cycle_post_onset"] for t in fault["fault_trials"] if t["dctg_alarm_cycle_post_onset"] is not None]
    std_c = [t["std_bms_alarm_cycle_post_onset"] for t in fault["fault_trials"] if t["std_bms_alarm_cycle_post_onset"] is not None]
    trial_ids = np.arange(1, len(fault["fault_trials"]) + 1)

    # Horizontal strip / paired dot-stem plot across the 20 randomized fault trials
    ax_d2.hlines(y=[1.0] * len(dctg_c), xmin=dctg_c, xmax=std_c, color=C_TEAL, alpha=0.22, lw=1.8, zorder=1)
    rng_j = np.random.default_rng(7)
    y_j1 = 1.0 + rng_j.uniform(-0.18, 0.18, size=len(dctg_c))
    y_j2 = 0.0 + rng_j.uniform(-0.18, 0.18, size=len(std_c))
    ax_d2.scatter(dctg_c, y_j1, color=C_BLUE, s=36, alpha=0.9, edgecolor="white", lw=0.5, zorder=3)
    ax_d2.scatter(std_c, y_j2, color=C_RED, s=36, alpha=0.9, edgecolor="white", lw=0.5, zorder=3)

    # Mean markers
    ax_d2.axvline(fsum["dctg_alarm_cycle_mean"], color=C_BLUE, lw=1.6, ls="--", zorder=2)
    ax_d2.axvline(fsum["std_bms_alarm_cycle_mean"], color=C_RED, lw=1.6, ls="--", zorder=2)

    box_d = (
        f"20 Fault + 20 Null Trials:\n"
        f"• Mean Lead Time: +{fsum['lead_time_advantage_cycles_mean']:.1f} ± {fsum['lead_time_advantage_cycles_std']:.1f} cyc\n"
        f"• Brick Isol. (1/96): {fsum['dctg_brick_localization_acc_pct']:.0f}%\n"
        f"• Cell Isol. (1/384): {fsum['dctg_exact_cell_localization_acc_pct']:.0f}%\n"
        f"• False Alarm Rate: {fsum['dctg_false_alarm_rate_pct']:.1f}%"
    )
    ax_d2.text(
        0.545, 0.42, box_d,
        transform=ax_d2.transAxes,
        fontsize=7.8,
        va="center",
        ha="center",
        color="#0F172A",
        zorder=5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=C_TEAL, lw=0.95, alpha=0.97),
    )

    ax_d2.set_yticks([0.0, 1.0])
    ax_d2.set_yticklabels(["Std BMS\n(20 Trials)", "DCTG Isolator\n(20 Trials)"], fontsize=8.4, fontweight="bold")
    ax_d2.set_xlabel("Alarm Trigger Cycle Post Micro-Short Onset [cycles]", fontsize=8.8)
    ax_d2.set_xlim(0, len(steps) - 1)
    ax_d2.set_ylim(-0.55, 1.55)
    ax_d2.grid(True, axis="x", alpha=0.5)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    json_path = ROOT / "artifacts" / "experiments" / "bold_bet2_pack_cascade.json"
    fig_path = ROOT / "artifacts" / "figures" / "bold_bet2_pack_cascade.png"

    if "--replot-only" in sys.argv and json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        generate_4panel_figure(payload, fig_path)
        print(f"Re-rendered figure from cached JSON -> {fig_path}")
        return

    t_start = time.time()
    print("=" * 78)
    print("BOLD BET #2: 384-Cell (96s4p) EV Pack Aging Cascade & Micro-Short Isolation")
    print("=" * 78)

    # 1. Empirical priors directly from consolidated lakehouse
    print("[1/4] Extracting empirical cell-to-cell variance & Arrhenius priors from lakehouse...")
    priors = extract_lakehouse_pack_priors(ROOT / "data" / "consolidated")
    k_check = verify_kirchhoff_invariants()
    print(
        f"      Lakehouse: {priors.n_lakehouse_cells} cells, {priors.n_lakehouse_cycles:,} cycles | "
        f"q_CV={priors.q_init_cv*100:.2f}%, DCIR_CV={priors.dcir_init_cv*100:.2f}%, "
        f"fade_CV={priors.fade_rate_cv*100:.2f}%, Ea={priors.ea_sei_j_mol/1000:.2f} kJ/mol"
    )
    print(
        f"      Kirchhoff invariant check: max_KCL={k_check['max_kcl_error_a']:.2e} A, "
        f"max_KVL={k_check['max_kvl_error_v']:.2e} V -> PASSED={k_check['passed']}"
    )

    cfg = PackConfig()

    # 2. 400-cycle 96s4p pack aging across 3 governance policies x 5 Monte Carlo seeds
    print("[2/4] Running 400-cycle 96s4p (384-cell) pack aging x 3 policies x 5 seeds...")
    t_ag = time.time()
    aging_res = run_400cycle_pack_comparison(
        priors=priors,
        cfg=cfg,
        n_cycles=400,
        seeds=(42, 101, 202, 303, 404),
    )
    print(f"      Completed 5-seed pack aging suite in {time.time() - t_ag:.1f}s")
    for pol, s in aging_res["mc_summary"].items():
        print(
            f"      {pol:24s} | EOL80={s['eol80_cycle_est']['mean']:5.1f}±{s['eol80_cycle_est']['std']:4.1f} cyc | "
            f"MWh@EOL80={s['cumulative_throughput_mwh_to_eol80']['mean']:5.2f} | "
            f"Cyc400={s['final_usable_kwh']['mean']:5.2f} kWh ({s['final_pack_soh_pct']['mean']:5.1f}%) | "
            f"Tmax={s['max_peak_temp_c']['mean']:4.1f}C | Gap={s['final_cutoff_gap_pct']['mean']:4.2f}% | "
            f"Hog={s['final_hog_ratio_max']['mean']:.3f} | Chg={s['mean_chg_time_min']['mean']:.1f}m"
        )

    # 3. 20 randomized internal micro-short fault-injection trials + 20 healthy null trials
    print("[3/4] Running 20 randomized micro-short fault trials + 20 null trials in 384-cell pack...")
    t_ms = time.time()
    fault_res = run_microshort_fault_benchmark(
        priors=priors,
        cfg=cfg,
        n_fault_trials=20,
        n_null_trials=20,
    )
    fsum = fault_res["summary"]
    print(f"      Completed 40-trial fault isolation suite in {time.time() - t_ms:.1f}s")
    print(
        f"      DCTG Alarm={fsum['dctg_alarm_cycle_mean']:.1f}±{fsum['dctg_alarm_cycle_std']:.1f} cyc "
        f"(R≈{fsum['dctg_r_short_at_alarm_mean_ohm']:.1f} Ohm, dT={fsum['dctg_dt_at_alarm_mean_c']:.2f} C) | "
        f"Std BMS={fsum['std_bms_alarm_cycle_mean']:.1f}±{fsum['std_bms_alarm_cycle_std']:.1f} cyc "
        f"(R≈{fsum['std_bms_r_short_at_alarm_mean_ohm']:.1f} Ohm)"
    )
    print(
        f"      Lead Time Advantage: +{fsum['lead_time_advantage_cycles_mean']:.2f}±{fsum['lead_time_advantage_cycles_std']:.2f} cycles "
        f"(range {fsum['lead_time_advantage_cycles_min']}..{fsum['lead_time_advantage_cycles_max']}) | "
        f"Brick(1/96)={fsum['dctg_brick_localization_acc_pct']:.1f}% | "
        f"Cell(1/384)={fsum['dctg_exact_cell_localization_acc_pct']:.1f}% | "
        f"False Alarm={fsum['dctg_false_alarm_rate_pct']:.1f}%"
    )

    # 4. Save verified JSON & render publication figure
    payload = {
        "experiment": "BOLD_BET_2_384CELL_96S4P_PACK_CASCADE_AND_MICROSHORT",
        "pack_topology": {
            "configuration": "96s4p",
            "total_cells": 384,
            "physical_grid": "16x24 cells (8x12 series bricks, 2x2 parallel sub-blocks)",
            "nominal_pack_energy_kwh": round(384 * priors.base_cell_q_ah * priors.nominal_cell_v / 1000.0, 2),
        },
        "kirchhoff_invariant_check": k_check,
        "empirical_lakehouse_priors": priors.to_dict(),
        "pack_aging_400c": aging_res,
        "microshort_fault_isolation": fault_res,
        "runtime_seconds": round(time.time() - t_start, 2),
    }

    json_path = ROOT / "artifacts" / "experiments" / "bold_bet2_pack_cascade.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fig_path = ROOT / "artifacts" / "figures" / "bold_bet2_pack_cascade.png"
    print(f"[4/4] Generating 4-panel publication figure -> {fig_path}")
    generate_4panel_figure(payload, fig_path)

    print(f"DONE in {time.time() - t_start:.1f}s!")
    print(f"  JSON:   {json_path}")
    print(f"  Figure: {fig_path}")


if __name__ == "__main__":
    main()
