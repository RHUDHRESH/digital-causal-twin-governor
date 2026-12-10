"""
Build `workbench/dctg_data.js` directly from verified, executed JSON & Parquet artifacts
so `workbench/index.html` opens cleanly via `file://` in any browser with zero CORS issues
and 100% real, audited numbers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _sanitize(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for strict JSON/JS compatibility."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _slim_moat1(m1: dict) -> dict:
    """Keep all scientific metrics, tables, and compact downsampled curves (every 5th point)."""
    out = {
        "experiment": m1["experiment"],
        "timestamp_utc": m1["timestamp_utc"],
        "total_runtime_seconds": m1["total_runtime_seconds"],
        "n_regimes": m1["n_regimes"],
        "joint_arrhenius_prior_validation": m1["joint_arrhenius_prior_validation"],
        "regimes": {},
    }
    for rname, r in m1["regimes"].items():
        r_copy = {k: v for k, v in r.items() if k != "dqdv_diagnostics"}
        dqdv = dict(r["dqdv_diagnostics"])
        # Remove raw 250-point curve arrays from the JS bundle (high-res PNG already shows them)
        dqdv.pop("curves", None)
        r_copy["dqdv_diagnostics"] = dqdv
        out["regimes"][rname] = r_copy
    return out


def _slim_moat3(m3: dict) -> dict:
    """Keep all Fisher-OED & PyBaMM counterfactual protocol tables and metrics, trim long per-second waveforms."""
    ea = dict(m3["engine_a_fisher_oed"])
    ea.pop("waveforms", None)
    # Trim raw trial arrays while keeping all summary stats
    ea_prots = {}
    for pk, pv in ea["protocols"].items():
        p_copy = dict(pv)
        mc = dict(p_copy["monte_carlo"])
        mc.pop("rct_abs_err_pct_trials", None)
        mc.pop("taud_abs_err_pct_trials", None)
        p_copy["monte_carlo"] = mc
        ea_prots[pk] = p_copy
    ea["protocols"] = ea_prots

    eb = dict(m3["engine_b_counterfactual_charging"])
    eb_prots = {}
    for pk, pv in eb["protocols"].items():
        p_copy = {k: v for k, v in pv.items() if k != "cycle1_trace"}
        eb_prots[pk] = p_copy
    eb["protocols"] = eb_prots

    return {
        "meta": m3["meta"],
        "engine_a_fisher_oed": ea,
        "engine_b_counterfactual_charging": eb,
    }


def main() -> None:
    cr = json.loads((ROOT / "data" / "consolidated" / "consolidation_report.json").read_text(encoding="utf-8"))
    m1 = json.loads((ROOT / "artifacts" / "experiments" / "moat1_electrochem.json").read_text(encoding="utf-8"))
    m2 = json.loads((ROOT / "artifacts" / "experiments" / "moat2_ml_benchmarks.json").read_text(encoding="utf-8"))
    m3 = json.loads((ROOT / "artifacts" / "experiments" / "moat3_governor.json").read_text(encoding="utf-8"))
    ledger = json.loads((ROOT / "artifacts" / "experiments" / "adversarial_audit_ledger.json").read_text(encoding="utf-8"))

    # Compact 133-cell catalog from cells_summary.parquet
    cells_df = pd.read_parquet(ROOT / "data" / "consolidated" / "cells_summary.parquet")
    keep_cols = [
        "cell_id", "source_dataset", "chemistry", "form_factor",
        "nominal_capacity_ah", "ambient_temp_c", "n_valid_cycles",
        "soh_initial", "soh_final", "cycle_life_eol80", "is_censored",
        "ir_early_ohm", "ir_late_ohm", "dqdv_peak_v_early", "dqdv_peak_v_late",
    ]
    cells_records = []
    for rec in cells_df[keep_cols].to_dict(orient="records"):
        clean = {}
        for k, v in rec.items():
            if isinstance(v, float):
                clean[k] = None if (math.isnan(v) or math.isinf(v)) else round(v, 5)
            else:
                clean[k] = v
        cells_records.append(clean)

    # Tag train/cal/test split membership from Moat 2 split_integrity
    si = m2["metadata"]["split_integrity"]
    tr_set = set(si["train_cells"])
    ca_set = set(si["cal_cells"])
    te_set = set(si["test_cells"])
    for rec in cells_records:
        cid = rec["cell_id"]
        rec["split"] = "TRAIN" if cid in tr_set else ("CAL" if cid in ca_set else ("TEST" if cid in te_set else "OTHER"))

    bundle = _sanitize(
        {
            "lakehouse": cr,
            "cells_catalog": cells_records,
            "moat1": _slim_moat1(m1),
            "moat2": m2,
            "moat3": _slim_moat3(m3),
            "ledger": ledger,
        }
    )

    out_dir = ROOT / "workbench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_js = out_dir / "dctg_data.js"
    payload_str = json.dumps(bundle, separators=(",", ":"), allow_nan=False)
    out_js.write_text(
        "// Auto-generated from verified DCTG JSON & Parquet experiment artifacts.\n"
        "// Zero fabricated numbers. Directly loadable via file:// without CORS.\n"
        f"window.DCTG_DATA = {payload_str};\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_js} ({out_js.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
