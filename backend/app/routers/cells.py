"""Cells & Live Telemetry Router (/api/v1/cells)."""

from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.database import DCTGDatabase
from backend.app.deps import get_db, get_request_id, get_runtime
from backend.app.engine_runtime import EngineRuntime
from backend.app.schemas import (
    CellCyclesResponse,
    CellDetailResponse,
    CellListResponse,
    CellSummary,
    JevDecideRequest,
    SOHPredictRequest,
    TelemetryIngestRequest,
    TelemetryIngestResponse,
    TelemetryRecord,
)

router = APIRouter(prefix="/cells", tags=["Cells & Telemetry"])


@router.get("", response_model=CellListResponse)
def list_cells(
    chemistry: Optional[str] = Query(default=None, description="Filter by chemistry (NMC, NCA, LCO, LFP, NMC_LCO)"),
    source_dataset: Optional[str] = Query(default=None, description="Filter by source lab (SNL, CALB, CALCE, HNEI, UL_PUR, NASA_PCoE)"),
    min_temp_c: Optional[float] = Query(default=None, ge=-40.0, le=85.0),
    max_temp_c: Optional[float] = Query(default=None, ge=-40.0, le=85.0),
    search: Optional[str] = Query(default=None, max_length=120),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: DCTGDatabase = Depends(get_db),
) -> CellListResponse:
    rows, total = db.list_cells(
        chemistry=chemistry,
        source_dataset=source_dataset,
        min_temp_c=min_temp_c,
        max_temp_c=max_temp_c,
        search=search,
        limit=limit,
        offset=offset,
    )
    return CellListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[CellSummary(**r) for r in rows],
    )


@router.get("/{cell_id}", response_model=CellDetailResponse)
def get_cell_detail(
    cell_id: str,
    db: DCTGDatabase = Depends(get_db),
    runtime: EngineRuntime = Depends(get_runtime),
) -> CellDetailResponse:
    cell = db.get_cell(cell_id)
    if cell is None:
        raise HTTPException(status_code=404, detail=f"Cell '{cell_id}' not found in DCTG lakehouse.")
    recent = db.get_recent_telemetry(cell_id, limit=20)
    return CellDetailResponse(
        cell=CellSummary(**cell),
        recent_telemetry=[TelemetryRecord(**t) for t in recent],
        eis_points_count=int(runtime.eis_counts_by_cell.get(cell_id, 0)),
    )


@router.get("/{cell_id}/cycles", response_model=CellCyclesResponse)
def get_cell_cycles(
    cell_id: str,
    max_points: int = Query(default=400, ge=10, le=5000, description="Max trajectory points (evenly downsampled if exceeded)"),
    runtime: EngineRuntime = Depends(get_runtime),
) -> CellCyclesResponse:
    traj = runtime.get_cell_cycles(cell_id, max_points=max_points)
    if traj is None:
        raise HTTPException(status_code=404, detail=f"Cycle trajectory for cell '{cell_id}' not found.")
    return CellCyclesResponse(**traj)


@router.post("/{cell_id}/telemetry", response_model=TelemetryIngestResponse, status_code=201)
def ingest_cell_telemetry(
    cell_id: str,
    payload: TelemetryIngestRequest,
    request_id: str = Depends(get_request_id),
    db: DCTGDatabase = Depends(get_db),
    runtime: EngineRuntime = Depends(get_runtime),
) -> TelemetryIngestResponse:
    t0 = time.perf_counter()
    cell = db.get_cell(cell_id)
    if cell is None:
        raise HTTPException(status_code=404, detail=f"Cell '{cell_id}' not found in DCTG lakehouse.")

    q_nom = float(cell["nominal_capacity_ah"])
    chem = str(cell["chemistry"])
    v_min = payload.v_min_v if payload.v_min_v is not None else max(0.5, min(2.5, payload.voltage_v - 0.5))
    v_max = payload.v_max_v if payload.v_max_v is not None else max(payload.voltage_v + 0.35, 3.6 if chem == "LFP" else 4.2)
    v_max = min(5.5, max(v_max, payload.voltage_v + 0.05))
    v_min = min(v_min, payload.voltage_v - 0.05)

    dq_pv = payload.dqdv_peak_v if payload.dqdv_peak_v is not None else (
        float(cell["dqdv_peak_v_early"]) if cell.get("dqdv_peak_v_early") is not None else payload.voltage_v
    )
    dq_ph = payload.dqdv_peak_height if payload.dqdv_peak_height is not None else (
        float(cell["dqdv_peak_height_early"]) if cell.get("dqdv_peak_height_early") is not None else q_nom * 1.5
    )
    dq_ah = payload.dqdv_area_high_v if payload.dqdv_area_high_v is not None else (0.0 if chem == "LFP" else q_nom * 0.16)
    dq_am = payload.dqdv_area_mid_v if payload.dqdv_area_mid_v is not None else (q_nom * 0.05 if chem == "LFP" else q_nom * 0.60)

    soh_req = SOHPredictRequest(
        cell_id=cell_id,
        chemistry=chem,
        cycle_index=payload.cycle_index,
        ambient_temp_c=float(cell["ambient_temp_c"]),
        temp_mean_c=payload.temp_c,
        temp_max_c=payload.temp_c + 1.5,
        v_min_v=v_min,
        v_max_v=v_max,
        v_mean_discharge_v=payload.voltage_v,
        dqdv_peak_v=dq_pv,
        dqdv_peak_height=dq_ph,
        dqdv_area_high_v=dq_ah,
        dqdv_area_mid_v=dq_am,
        nominal_capacity_ah=q_nom,
        internal_resistance_ohm=payload.internal_resistance_ohm,
        coulombic_efficiency=payload.coulombic_efficiency,
        dod=float(cell["dod"]) if cell.get("dod") is not None else 1.0,
    )
    soh_res = runtime.predict_soh(soh_req)

    jev_req = JevDecideRequest(
        cell_id=cell_id,
        chemistry=chem,
        cycle_index=payload.cycle_index,
        soh=soh_res["predicted_soh"],
        temp_c=payload.temp_c,
        c_rate=payload.c_rate,
        voltage_v=payload.voltage_v,
        v_max_v=v_max,
        dqdv_peak_v=dq_pv,
        dqdv_ah_norm=dq_ah / max(q_nom, 0.1),
        dqdv_am_norm=dq_am / max(q_nom, 0.1),
        internal_resistance_ohm=payload.internal_resistance_ohm,
        phi_sep_mv=payload.phi_sep_mv if payload.phi_sep_mv is not None else (-30.0 if payload.temp_c > 15.0 else -115.0),
        ood_distance=soh_res["ood_distance"],
        fisher_crlb_pct=payload.fisher_crlb_pct if payload.fisher_crlb_pct is not None else 4.0,
        byzantine_z_score=payload.byzantine_z_score,
    )
    jev_res = runtime.jev_decide(jev_req)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    ingest_id, created_at = db.insert_telemetry(
        request_id=request_id,
        cell_id=cell_id,
        cycle_index=payload.cycle_index,
        voltage_v=payload.voltage_v,
        temp_c=payload.temp_c,
        internal_resistance_ohm=payload.internal_resistance_ohm,
        c_rate=payload.c_rate,
        predicted_soh=soh_res["predicted_soh"],
        soh_lower=soh_res["soh_lower"],
        soh_upper=soh_res["soh_upper"],
        ood_distance=soh_res["ood_distance"],
        abstained=soh_res["abstained"],
        directive=soh_res["directive"].value,
        jev_action=jev_res["action"].value,
        jev_confidence=jev_res["confidence"],
        payload=payload.model_dump(),
    )

    audit_id = db.log_inference_audit(
        request_id=request_id,
        endpoint="/api/v1/cells/{cell_id}/telemetry",
        cell_id=cell_id,
        chemistry=chem,
        latency_ms=total_ms,
        predicted_soh=soh_res["predicted_soh"],
        lower_bound=soh_res["soh_lower"],
        upper_bound=soh_res["soh_upper"],
        ood_distance=soh_res["ood_distance"],
        ood_threshold=soh_res["ood_threshold"],
        abstained=soh_res["abstained"],
        directive=soh_res["directive"].value,
        jev_action=jev_res["action"].value,
        jev_confidence=jev_res["confidence"],
        metadata={"ingest_id": ingest_id, "cycle_index": payload.cycle_index},
    )

    return TelemetryIngestResponse(
        ingest_id=ingest_id,
        audit_id=audit_id,
        request_id=request_id,
        cell_id=cell_id,
        cycle_index=payload.cycle_index,
        predicted_soh=soh_res["predicted_soh"],
        soh_lower=soh_res["soh_lower"],
        soh_upper=soh_res["soh_upper"],
        ood_distance=soh_res["ood_distance"],
        ood_threshold=soh_res["ood_threshold"],
        abstained=soh_res["abstained"],
        directive=soh_res["directive"],
        jev_action=jev_res["action"],
        jev_confidence=jev_res["confidence"],
        jev_rationale=jev_res["rationale"],
        latency_ms=total_ms,
        created_at=created_at,
    )
