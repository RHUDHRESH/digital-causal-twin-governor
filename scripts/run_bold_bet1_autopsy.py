"""
Execution & Publication Figure Pipeline for BOLD BET #1:
Zero-Teardown Virtual Cell Autopsy (Blind-Validated Against Physical NASA EIS).

Outputs:
  - artifacts/experiments/bold_bet1_virtual_autopsy.json
  - artifacts/figures/bold_bet1_virtual_autopsy.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dctg.virtual_autopsy import (
    BlindEISValidator,
    CellAutopsySummary,
    VirtualCellAutopsy,
    compute_mechanistic_fingerprint,
    load_batterylife_discharge_curves,
    load_nasa_discharge_curves,
)


def _setup_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Calibri", "Segoe UI", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
    })


def generate_four_panel_figure(
    nasa_summaries: Dict[str, CellAutopsySummary],
    eis_report: Dict[str, Any],
    merged_eis: pd.DataFrame,
    fingerprints: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Create a publication-grade 4-panel figure with generous spacing and zero overlap."""
    _setup_pub_style()

    fig = plt.figure(figsize=(16.8, 12.2), dpi=300)
    outer = gridspec.GridSpec(
        2, 2,
        figure=fig,
        wspace=0.29,
        hspace=0.33,
        left=0.06,
        right=0.975,
        top=0.905,
        bottom=0.105,
    )

    fig.suptitle(
        "BOLD BET #1: Zero-Teardown Virtual Cell Autopsy — Blind-Validated Against Physical NASA EIS",
        fontsize=14.5,
        fontweight="bold",
        y=0.965,
        color="#111827",
    )
    fig.text(
        0.5, 0.935,
        "Mechanistic Dual-Electrode Stoichiometry + Kinetic Overpotential MAP Gauss-Newton Inversion (636 Real NASA Cycles + 4 Multi-Chemistry Systems; Zero EIS Used in Fitting)",
        ha="center",
        fontsize=10.2,
        color="#4b5563",
        style="italic",
    )

    # =========================================================================
    # PANEL A: Split Sub-Grid — Top: V(Q) Fit, Bottom: dQ/dV Fit (NASA B0005)
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 0], height_ratios=[1.25, 1.0], hspace=0.34
    )
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    b5 = nasa_summaries["B0005"]
    rec_fresh = b5.sample_reconstructions["cycle_1"]
    rec_aged = b5.sample_reconstructions["cycle_168"]

    c_fresh = "#1d4ed8"
    c_aged = "#dc2626"

    ax_a1.plot(
        rec_fresh["q_ah"], rec_fresh["v_meas"],
        color=c_fresh, lw=2.3, alpha=0.85, label=f"Fresh Cyc 1 Measured"
    )
    ax_a1.plot(
        rec_fresh["q_ah"], rec_fresh["v_model"],
        color="#93c5fd", lw=1.8, ls="--", label=f"Cyc 1 Autopsy (RMSE={rec_fresh['rmse_mv']:.1f} mV)"
    )
    ax_a1.plot(
        rec_aged["q_ah"], rec_aged["v_meas"],
        color=c_aged, lw=2.3, alpha=0.85, label=f"Aged Cyc 168 Measured"
    )
    ax_a1.plot(
        rec_aged["q_ah"], rec_aged["v_model"],
        color="#fca5a5", lw=1.8, ls="--", label=f"Cyc 168 Autopsy (RMSE={rec_aged['rmse_mv']:.1f} mV)"
    )
    ax_a1.set_title("A. NASA B0005 Voltage & Incremental Capacity Reconstruction", loc="left", pad=8)
    ax_a1.set_xlabel("Discharged Capacity Q [Ah]")
    ax_a1.set_ylabel("Terminal Voltage [V]")
    ax_a1.set_ylim(2.55, 4.18)
    ax_a1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, ncol=1, fontsize=8.3)
    ax_a1.text(
        0.98, 0.94,
        f"B0005 All 168 Cycles:\nMedian RMSE = {b5.voltage_rmse_median_mv:.2f} mV",
        transform=ax_a1.transAxes,
        ha="right", va="top",
        fontsize=8.8, fontweight="bold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eff6ff", edgecolor="#93c5fd", lw=1.0),
    )

    # Bottom subpanel: dQ/dV(V)
    ax_a2.plot(rec_fresh["dqdv_meas_v"], rec_fresh["dqdv_meas"], color=c_fresh, lw=2.1, alpha=0.85, label="Cyc 1 Meas dQ/dV")
    ax_a2.plot(rec_fresh["dqdv_model_v"], rec_fresh["dqdv_model"], color="#60a5fa", lw=1.6, ls="--", label="Cyc 1 Model dQ/dV")
    ax_a2.plot(rec_aged["dqdv_meas_v"], rec_aged["dqdv_meas"], color=c_aged, lw=2.1, alpha=0.85, label="Cyc 168 Meas dQ/dV")
    ax_a2.plot(rec_aged["dqdv_model_v"], rec_aged["dqdv_model"], color="#f87171", lw=1.6, ls="--", label="Cyc 168 Model dQ/dV")
    ax_a2.set_xlabel("Terminal Voltage [V]")
    ax_a2.set_ylabel("|dQ/dV| [Ah/V]")
    ax_a2.set_xlim(3.15, 4.02)
    ax_a2.set_ylim(0.0, 6.2)
    ax_a2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, ncol=2, fontsize=8.0)

    # =========================================================================
    # PANEL B: Full-Lifetime Decomposed Internal Health Trajectories (B0005 & B0006)
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    df5 = nasa_summaries["B0005"].to_dataframe()
    df6 = nasa_summaries["B0006"].to_dataframe()

    col_lli = "#dc2626"
    col_lam_pe = "#2563eb"
    col_lam_ne = "#059669"

    # B0005 (solid lines + 95% Laplace credible bands)
    for col_name, se_name, color, lbl in [
        ("lli_pct", "lli_se_pct", col_lli, "LLI % (B0005)"),
        ("lam_pe_pct", "lam_pe_se_pct", col_lam_pe, "LAM_pe % (B0005)"),
        ("lam_ne_pct", "lam_ne_se_pct", col_lam_ne, "LAM_ne % (B0005)"),
    ]:
        y = df5[col_name].to_numpy()
        ci = 1.96 * df5[se_name].to_numpy()
        ax_b.plot(df5["cycle"], y, color=color, lw=2.3, label=lbl)
        ax_b.fill_between(df5["cycle"], y - ci, y + ci, color=color, alpha=0.14)

    # B0006 (dashed lines + subtle 95% Laplace credible bands)
    for col_name, se_name, color, lbl in [
        ("lli_pct", "lli_se_pct", col_lli, "LLI % (B0006)"),
        ("lam_pe_pct", "lam_pe_se_pct", col_lam_pe, "LAM_pe % (B0006)"),
        ("lam_ne_pct", "lam_ne_se_pct", col_lam_ne, "LAM_ne % (B0006)"),
    ]:
        y = df6[col_name].to_numpy()
        ci = 1.96 * df6[se_name].to_numpy()
        ax_b.plot(df6["cycle"], y, color=color, lw=1.9, ls="--", alpha=0.88, label=lbl)
        ax_b.fill_between(df6["cycle"], y - ci, y + ci, color=color, alpha=0.07)

    ax_b.axhline(20.0, color="#6b7280", ls=":", lw=1.2, alpha=0.7)
    ax_b.text(4, 20.8, "20% EOL Reference", fontsize=8.3, color="#4b5563")
    ax_b.set_title("B. Decomposed Microscopic Health Trajectories (±95% Laplace CI)", loc="left", pad=8)
    ax_b.set_xlabel("Discharge Cycle Number")
    ax_b.set_ylabel("Internal Degradation Mode [%]")
    ax_b.set_xlim(1, 170)
    ax_b.set_ylim(-2.5, 49.0)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, ncol=2, fontsize=8.4)
    ax_b.text(
        0.98, 0.05,
        f"Cycle 168 Autopsy:\n"
        f"B0005: LLI {df5['lli_pct'].iloc[-1]:.1f}%, LAM_pe {df5['lam_pe_pct'].iloc[-1]:.1f}%, LAM_ne {df5['lam_ne_pct'].iloc[-1]:.1f}%\n"
        f"B0006: LLI {df6['lli_pct'].iloc[-1]:.1f}%, LAM_pe {df6['lam_pe_pct'].iloc[-1]:.1f}%, LAM_ne {df6['lam_ne_pct'].iloc[-1]:.1f}%",
        transform=ax_b.transAxes,
        ha="right", va="bottom",
        fontsize=8.3, color="#1f2937",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9fafb", edgecolor="#d1d5db", lw=1.0),
    )

    # =========================================================================
    # PANEL C: BLIND VALIDATION — Voltage-Only R_eff vs Held-Out Physical EIS
    # =========================================================================
    ax_c = fig.add_subplot(outer[1, 0])
    cell_styles = {
        "B0005": ("#2563eb", "o"),
        "B0006": ("#dc2626", "s"),
        "B0007": ("#059669", "^"),
        "B0018": ("#d97706", "D"),
    }

    for cid in ["B0005", "B0006", "B0007", "B0018"]:
        g = merged_eis[merged_eis["cell_id"] == cid]
        color, marker = cell_styles[cid]
        rc = eis_report["per_cell_metrics"][cid]["pearson_r"]
        rhoc = eis_report["per_cell_metrics"][cid]["spearman_rho"]
        ax_c.scatter(
            g["reff_ohm"] * 1000.0,
            g["r_total_ohm"] * 1000.0,
            s=28,
            alpha=0.78,
            color=color,
            marker=marker,
            edgecolors="white",
            linewidths=0.4,
            label=f"{cid} (n={len(g)}, r={rc:.3f}, ρ={rhoc:.3f})",
        )

    # Pooled linear regression + 95% confidence band
    x_all = merged_eis["reff_ohm"].to_numpy() * 1000.0
    y_all = merged_eis["r_total_ohm"].to_numpy() * 1000.0
    slope, intercept = np.polyfit(x_all, y_all, 1)
    x_line = np.linspace(x_all.min() - 3, x_all.max() + 3, 200)
    y_line = slope * x_line + intercept
    resid = y_all - (slope * x_all + intercept)
    s_err = np.sqrt(np.sum(resid**2) / (len(x_all) - 2))
    ci_band = 1.96 * s_err * np.sqrt(
        1.0 / len(x_all) + (x_line - np.mean(x_all)) ** 2 / np.sum((x_all - np.mean(x_all)) ** 2)
    )
    ax_c.plot(x_line, y_line, color="#111827", lw=2.2, label="Pooled Linear Ohmic-EIS Bridge")
    ax_c.fill_between(x_line, y_line - ci_band, y_line + ci_band, color="#9ca3af", alpha=0.25)

    pm = eis_report["pooled_metrics"]
    loco = eis_report["leave_one_cell_out_eis_prediction"]
    dloco = eis_report["bol_anchored_delta_eis_loco"]

    ax_c.set_title("C. Blind Validation: Voltage-Only R_eff vs Held-Out Physical EIS (Re + Rct)", loc="left", pad=8)
    ax_c.set_xlabel("Voltage-Only Inverted R_eff (25°C) [mΩ]")
    ax_c.set_ylabel("Held-Out Physical NASA EIS  Re + Rct [mΩ]")
    ax_c.set_xlim(140, 258)
    ax_c.set_ylim(95, 195)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=8.2)
    ax_c.text(
        0.03, 0.96,
        f"BLIND EIS PROOF (n = {eis_report['n_matched_cycle_eis_pairs']} cycles, 4 cells)\n"
        f"Pooled Pearson r = {pm['pearson_r']:.4f} (p = {pm['pearson_p']:.1e})\n"
        f"Pooled Spearman ρ = {pm['spearman_rho']:.4f}  |  R² = {pm['r2_linear']:.3f}\n"
        f"Strict LOCO EIS MAE = {loco['overall_mae_mohm']:.2f} mΩ ({loco['overall_mape_pct']:.1f}% MAPE)\n"
        f"Held-out B0005: {loco['folds']['B0005']['mae_mohm']:.2f} mΩ | B0007: {loco['folds']['B0007']['mae_mohm']:.2f} mΩ",
        transform=ax_c.transAxes,
        ha="left", va="top",
        fontsize=8.4, fontweight="bold", color="#111827",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fefce8", edgecolor="#f59e0b", lw=1.1),
    )

    # =========================================================================
    # PANEL D: Cross-Chemistry Virtual Autopsy Mechanistic Fingerprint Comparison
    # =========================================================================
    ax_d = fig.add_subplot(outer[1, 1])

    labels = [
        f"{fp['chemistry'].replace('_', ' ')}\n(SoH {fp['soh_final_pct']:.0f}%, {fp['voltage_rmse_median_mv']:.1f}mV)"
        for fp in fingerprints
    ]
    y_pos = np.arange(len(fingerprints))

    s_lli = np.array([fp["normalized_shares"]["lli_share_pct"] for fp in fingerprints])
    s_lam_pe = np.array([fp["normalized_shares"]["lam_pe_share_pct"] for fp in fingerprints])
    s_lam_ne = np.array([fp["normalized_shares"]["lam_ne_share_pct"] for fp in fingerprints])
    s_res = np.array([fp["normalized_shares"]["resistance_share_pct"] for fp in fingerprints])

    bar_h = 0.56
    b1 = ax_d.barh(y_pos, s_lli, height=bar_h, color="#dc2626", alpha=0.88, label="LLI (SEI / Li Loss)")
    b2 = ax_d.barh(y_pos, s_lam_pe, left=s_lli, height=bar_h, color="#2563eb", alpha=0.88, label="LAM_pe (Cathode Loss)")
    b3 = ax_d.barh(y_pos, s_lam_ne, left=s_lli + s_lam_pe, height=bar_h, color="#059669", alpha=0.88, label="LAM_ne (Anode Loss)")
    b4 = ax_d.barh(y_pos, s_res, left=s_lli + s_lam_pe + s_lam_ne, height=bar_h, color="#d97706", alpha=0.88, label="Kinetic ΔR_eff Growth")

    # Annotate segments >= 10% directly inside bars
    for row_i in range(len(fingerprints)):
        vals = [s_lli[row_i], s_lam_pe[row_i], s_lam_ne[row_i], s_res[row_i]]
        lefts = [0.0, s_lli[row_i], s_lli[row_i] + s_lam_pe[row_i], s_lli[row_i] + s_lam_pe[row_i] + s_lam_ne[row_i]]
        for val, left in zip(vals, lefts):
            if val >= 9.5:
                ax_d.text(
                    left + val / 2.0,
                    row_i,
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.6,
                    fontweight="bold",
                )

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 100)
    ax_d.set_xlabel("Normalized Mechanistic Degradation Mode Share [%]")
    ax_d.set_title("D. Cross-Chemistry Virtual Autopsy Fingerprint (Matched ~72–79% SoH)", loc="left", pad=8)
    ax_d.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.155),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        fontsize=8.6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("BOLD BET #1: Zero-Teardown Virtual Cell Autopsy (Blind EIS Validation)")
    print("=" * 78)

    # -------------------------------------------------------------------------
    # 1. NASA PCoE Full 636-Cycle Voltage-Only Virtual Autopsy (ZERO EIS!)
    # -------------------------------------------------------------------------
    nasa_cells = ["B0005", "B0006", "B0007", "B0018"]
    nasa_inverter = VirtualCellAutopsy(
        chemistry_key="NASA_LCO",
        enable_temperature_arrhenius=True,
        structural_step_sigma_ah=0.05,
        stoich_step_sigma=0.03,
        sigma_v_prior_v=0.012,
    )

    nasa_summaries: Dict[str, CellAutopsySummary] = {}
    nasa_dfs: List[pd.DataFrame] = []
    total_nasa_cycles = 0

    for cid in nasa_cells:
        mat_path = REPO_ROOT / "data" / "raw" / "nasa" / f"{cid}.mat"
        curves = load_nasa_discharge_curves(mat_path, cell_name=cid)
        summary = nasa_inverter.run_cell_autopsy(
            curves, save_reconstruction_indices=[0, len(curves) // 2, len(curves) - 1]
        )
        nasa_summaries[cid] = summary
        nasa_dfs.append(summary.to_dataframe())
        total_nasa_cycles += summary.n_cycles
        last = summary.records[-1]
        first = summary.records[0]
        print(
            f"[NASA {cid}] cycles={summary.n_cycles:3d} | "
            f"RMSE med={summary.voltage_rmse_median_mv:5.2f} mV (mean={summary.voltage_rmse_mean_mv:5.2f} mV) | "
            f"Final LLI={last.lli_pct:5.1f}±{1.96*last.lli_se_pct:4.1f}%, "
            f"LAM_ne={last.lam_ne_pct:5.1f}±{1.96*last.lam_ne_se_pct:4.1f}%, "
            f"LAM_pe={last.lam_pe_pct:5.1f}±{1.96*last.lam_pe_se_pct:4.1f}% | "
            f"R_eff={first.reff_ohm*1000:5.1f}->{last.reff_ohm*1000:5.1f} mOhm"
        )

    nasa_df = pd.concat(nasa_dfs, ignore_index=True)
    overall_nasa_rmse_med = float(nasa_df["voltage_rmse_mv"].median())
    overall_nasa_rmse_mean = float(nasa_df["voltage_rmse_mv"].mean())
    print(
        f"--> Total NASA cycles inverted: {total_nasa_cycles} | "
        f"Overall median RMSE = {overall_nasa_rmse_med:.2f} mV (mean = {overall_nasa_rmse_mean:.2f} mV)"
    )

    # -------------------------------------------------------------------------
    # 2. STRICT POST-HOC BLIND VALIDATION AGAINST HELD-OUT PHYSICAL NASA EIS
    # -------------------------------------------------------------------------
    eis_path = REPO_ROOT / "data" / "consolidated" / "nasa_eis.parquet"
    eis_report, merged_eis = BlindEISValidator.validate(nasa_df, eis_path, cells=nasa_cells)

    pm = eis_report["pooled_metrics"]
    loco = eis_report["leave_one_cell_out_eis_prediction"]
    dloco = eis_report["bol_anchored_delta_eis_loco"]
    print("\n--- BLIND EIS VALIDATION (ZERO EIS SEEN DURING FITTING) ---")
    print(
        f"Matched pairs: {eis_report['n_matched_cycle_eis_pairs']} | "
        f"Pooled Pearson r = {pm['pearson_r']:.4f} (p = {pm['pearson_p']:.2e}) | "
        f"Spearman rho = {pm['spearman_rho']:.4f} | R^2 = {pm['r2_linear']:.4f}"
    )
    for cid, m in eis_report["per_cell_metrics"].items():
        fold = loco["folds"][cid]
        print(
            f"  {cid}: r = {m['pearson_r']:.4f}, rho = {m['spearman_rho']:.4f} | "
            f"Blind LOCO EIS MAE = {fold['mae_mohm']:5.2f} mOhm ({fold['mape_pct']:.1f}%)"
        )
    print(
        f"  OVERALL STRICT LOCO EIS MAE = {loco['overall_mae_mohm']:.2f} mOhm "
        f"(RMSE = {loco['overall_rmse_mohm']:.2f} mOhm, MAPE = {loco['overall_mape_pct']:.1f}%)"
    )
    print(
        f"  BOL-ANCHORED DELTA-EIS LOCO MAE = {dloco['overall_delta_mae_mohm']:.2f} mOhm "
        f"(Delta R^2 = {dloco['overall_delta_r2']:.4f})"
    )

    # -------------------------------------------------------------------------
    # 3. Cross-Chemistry Virtual Autopsy Fingerprints (NASA, CALCE, SNL)
    # -------------------------------------------------------------------------
    print("\n--- CROSS-CHEMISTRY VIRTUAL AUTOPSY FINGERPRINTS ---")
    fingerprints: List[Dict[str, Any]] = [compute_mechanistic_fingerprint(nasa_summaries["B0005"])]

    multichem_specs = [
        (
            "CALCE_LCO",
            "CALCE_CS2_35",
            REPO_ROOT / "data" / "raw" / "batterylife_extracted" / "CALCE" / "CALCE_CS2_35.pkl",
            0.72,
            2.70,
            25.0,
        ),
        (
            "SNL_NMC",
            "SNL_18650_NMC_25C_0-100_0.5-0.5C_b",
            REPO_ROOT / "data" / "raw" / "batterylife_extracted" / "SNL" / "SNL_18650_NMC_25C_0-100_0.5-0.5C_b.pkl",
            0.72,
            2.75,
            25.0,
        ),
        (
            "SNL_NCA",
            "SNL_18650_NCA_15C_0-100_0.5-2C_a",
            REPO_ROOT / "data" / "raw" / "batterylife_extracted" / "SNL" / "SNL_18650_NCA_15C_0-100_0.5-2C_a.pkl",
            0.72,
            2.75,
            15.0,
        ),
        (
            "SNL_LFP",
            "SNL_18650_LFP_25C_0-100_0.5-3C_a",
            REPO_ROOT / "data" / "raw" / "batterylife_extracted" / "SNL" / "SNL_18650_LFP_25C_0-100_0.5-3C_a.pkl",
            0.72,
            2.65,
            25.0,
        ),
    ]

    for chem_key, cell_label, pkl_path, soh_stop, v_floor, amb_t in multichem_specs:
        curves = load_batterylife_discharge_curves(
            pkl_path,
            cell_label=cell_label,
            target_soh_stop=soh_stop,
            max_cycles=35,
            v_floor=v_floor,
            ambient_temp_c=amb_t,
        )
        inv = VirtualCellAutopsy(
            chemistry_key=chem_key,
            enable_temperature_arrhenius=False,  # isothermal chamber checkups
            structural_step_sigma_ah=0.06,
            stoich_step_sigma=0.04,
            sigma_v_prior_v=0.012,
        )
        summ = inv.run_cell_autopsy(curves, save_reconstruction_indices=[0, len(curves) - 1])
        fp = compute_mechanistic_fingerprint(summ)
        fingerprints.append(fp)

    for fp in fingerprints:
        rm = fp["raw_modes"]
        sh = fp["normalized_shares"]
        print(
            f"  {fp['chemistry']:10s} ({fp['cell_id']}): "
            f"SoH={fp['soh_final_pct']:4.1f}% (cyc {fp['cycle_start']}->{fp['cycle_end']:4d}) | "
            f"RMSE_med={fp['voltage_rmse_median_mv']:5.2f} mV | "
            f"LLI={rm['lli_pct']:4.1f}%, LAM_ne={rm['lam_ne_pct']:4.1f}%, LAM_pe={rm['lam_pe_pct']:4.1f}%, "
            f"dR={rm['delta_reff_pct']:+5.1f}% | "
            f"Shares=[LLI {sh['lli_share_pct']:.0f}%, LAM_pe {sh['lam_pe_share_pct']:.0f}%, "
            f"LAM_ne {sh['lam_ne_share_pct']:.0f}%, R {sh['resistance_share_pct']:.0f}%] "
            f"-> {fp['dominant_mode']}"
        )

    # -------------------------------------------------------------------------
    # 4. Save Verified Experiment JSON & Publication Figure
    # -------------------------------------------------------------------------
    json_out = REPO_ROOT / "artifacts" / "experiments" / "bold_bet1_virtual_autopsy.json"
    fig_out = REPO_ROOT / "artifacts" / "figures" / "bold_bet1_virtual_autopsy.png"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    fig_out.parent.mkdir(parents=True, exist_ok=True)

    # Compact per-cell NASA summary + full trajectories
    nasa_payload: Dict[str, Any] = {}
    for cid, summ in nasa_summaries.items():
        df_c = summ.to_dataframe()
        last = summ.records[-1]
        first = summ.records[0]
        nasa_payload[cid] = {
            "n_cycles": summ.n_cycles,
            "cathode_ocp": summ.cathode_ocp,
            "anode_ocp": summ.anode_ocp,
            "fresh_blueprint": summ.fresh_blueprint,
            "voltage_rmse_median_mv": summ.voltage_rmse_median_mv,
            "voltage_rmse_mean_mv": summ.voltage_rmse_mean_mv,
            "voltage_rmse_p95_mv": summ.voltage_rmse_p95_mv,
            "cycle1_rmse_mv": float(first.voltage_rmse_mv),
            "final_cycle_rmse_mv": float(last.voltage_rmse_mv),
            "final_soh_pct": float(last.soh_pct),
            "final_lli_pct": float(last.lli_pct),
            "final_lli_ci95_pct": float(1.96 * last.lli_se_pct),
            "final_lam_ne_pct": float(last.lam_ne_pct),
            "final_lam_ne_ci95_pct": float(1.96 * last.lam_ne_se_pct),
            "final_lam_pe_pct": float(last.lam_pe_pct),
            "final_lam_pe_ci95_pct": float(1.96 * last.lam_pe_se_pct),
            "reff_bol_mohm": float(first.reff_ohm * 1000.0),
            "reff_eol_mohm": float(last.reff_ohm * 1000.0),
            "reff_se_median_mohm": float(df_c["reff_se_ohm"].median() * 1000.0),
            "trajectories": {
                "cycle": df_c["cycle"].astype(int).tolist(),
                "soh_pct": np.round(df_c["soh_pct"], 3).tolist(),
                "lli_pct": np.round(df_c["lli_pct"], 3).tolist(),
                "lli_se_pct": np.round(df_c["lli_se_pct"], 3).tolist(),
                "lam_ne_pct": np.round(df_c["lam_ne_pct"], 3).tolist(),
                "lam_ne_se_pct": np.round(df_c["lam_ne_se_pct"], 3).tolist(),
                "lam_pe_pct": np.round(df_c["lam_pe_pct"], 3).tolist(),
                "lam_pe_se_pct": np.round(df_c["lam_pe_se_pct"], 3).tolist(),
                "reff_mohm": np.round(df_c["reff_ohm"] * 1000.0, 3).tolist(),
                "reff_se_mohm": np.round(df_c["reff_se_ohm"] * 1000.0, 3).tolist(),
                "taud_mohm": np.round(df_c["taud_ohm"] * 1000.0, 3).tolist(),
                "voltage_rmse_mv": np.round(df_c["voltage_rmse_mv"], 3).tolist(),
            },
        }

    payload = {
        "experiment": "BOLD_BET_1_ZERO_TEARDOWN_VIRTUAL_CELL_AUTOPSY",
        "scientific_integrity": {
            "eis_used_in_voltage_inverter": False,
            "data_leakage": False,
            "inverter_inputs": ["V(t)", "I(t)", "T(t)", "Q(t)"],
            "blind_validation_target": "data/consolidated/nasa_eis.parquet (Re + Rct)",
            "uncertainty_method": "Gauss-Newton Laplace covariance + Jacobian delta method",
        },
        "nasa_summary": {
            "total_discharge_cycles_inverted": total_nasa_cycles,
            "overall_voltage_rmse_median_mv": overall_nasa_rmse_med,
            "overall_voltage_rmse_mean_mv": overall_nasa_rmse_mean,
            "cells": nasa_payload,
        },
        "blind_eis_validation": eis_report,
        "cross_chemistry_fingerprints": fingerprints,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    generate_four_panel_figure(nasa_summaries, eis_report, merged_eis, fingerprints, fig_out)

    elapsed = time.perf_counter() - t0
    print(f"\nSaved JSON   -> {json_out}")
    print(f"Saved Figure -> {fig_out}")
    print(f"Total runtime: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
