"""ML Inference, Laya-v2 OOD Gating, Jev System-One Decisions & Audit Trail Router."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query

from backend.app.database import DCTGDatabase
from backend.app.deps import get_db, get_request_id, get_runtime
from backend.app.engine_runtime import EngineRuntime
from backend.app.schemas import (
    AuditLogEntry,
    EOLPredictRequest,
    EOLPredictResponse,
    JevDecideRequest,
    JevDecideResponse,
    SOHPredictRequest,
    SOHPredictResponse,
)

router = APIRouter(tags=["Inference & Jev System-One"])


@router.post("/predict/soh", response_model=SOHPredictResponse)
def predict_soh(
    req: SOHPredictRequest,
    request_id: str = Depends(get_request_id),
    db: DCTGDatabase = Depends(get_db),
    runtime: EngineRuntime = Depends(get_runtime),
) -> SOHPredictResponse:
    res = runtime.predict_soh(req)
    audit_id = db.log_inference_audit(
        request_id=request_id,
        endpoint="/api/v1/predict/soh",
        cell_id=req.cell_id,
        chemistry=res["chemistry"],
        latency_ms=res["latency_ms"],
        predicted_soh=res["predicted_soh"],
        lower_bound=res["soh_lower"],
        upper_bound=res["soh_upper"],
        ood_distance=res["ood_distance"],
        ood_threshold=res["ood_threshold"],
        abstained=res["abstained"],
        directive=res["directive"].value,
        jev_action=res["recommended_action"].value,
        metadata={"cycle_index": req.cycle_index, "physics_prior_soh": res["physics_prior_soh"]},
    )
    return SOHPredictResponse(
        request_id=request_id,
        audit_id=audit_id,
        cell_id=req.cell_id,
        **res,
    )


@router.post("/predict/eol", response_model=EOLPredictResponse)
def predict_eol(
    req: EOLPredictRequest,
    request_id: str = Depends(get_request_id),
    db: DCTGDatabase = Depends(get_db),
    runtime: EngineRuntime = Depends(get_runtime),
) -> EOLPredictResponse:
    res = runtime.predict_eol(req)
    audit_id = db.log_inference_audit(
        request_id=request_id,
        endpoint="/api/v1/predict/eol",
        cell_id=req.cell_id,
        chemistry=res["chemistry"],
        latency_ms=res["latency_ms"],
        predicted_soh=None,
        lower_bound=res["eol_lower_cycles"],
        upper_bound=res["eol_upper_cycles"],
        abstained=False,
        directive="ACCEPT",
        metadata={
            "predicted_eol80_cycles": res["predicted_eol80_cycles"],
            "observed_eol80_cycles": res["observed_eol80_cycles"],
        },
    )
    return EOLPredictResponse(
        request_id=request_id,
        audit_id=audit_id,
        cell_id=req.cell_id,
        **res,
    )


@router.post("/jev/decide", response_model=JevDecideResponse)
def jev_system_one_decide(
    req: JevDecideRequest,
    request_id: str = Depends(get_request_id),
    db: DCTGDatabase = Depends(get_db),
    runtime: EngineRuntime = Depends(get_runtime),
) -> JevDecideResponse:
    res = runtime.jev_decide(req)
    audit_id = db.log_inference_audit(
        request_id=request_id,
        endpoint="/api/v1/jev/decide",
        cell_id=req.cell_id,
        chemistry=req.chemistry.upper(),
        latency_ms=res["latency_ms"],
        predicted_soh=req.soh,
        ood_distance=res["ood_distance"],
        ood_threshold=res["ood_threshold"],
        abstained=res["abstained_ood"],
        directive=res["directive"].value,
        jev_action=res["action"].value,
        jev_confidence=res["confidence"],
        metadata={
            "expected_utility": res["expected_utility"],
            "risk_score": res["risk_score"],
            "safety_interlocks": res["safety_interlocks"],
        },
    )
    return JevDecideResponse(
        request_id=request_id,
        audit_id=audit_id,
        cell_id=req.cell_id,
        **res,
    )


@router.get("/audits/recent", response_model=List[AuditLogEntry])
def get_recent_audits(
    limit: int = Query(default=50, ge=1, le=500),
    endpoint: Optional[str] = Query(default=None),
    cell_id: Optional[str] = Query(default=None),
    db: DCTGDatabase = Depends(get_db),
) -> List[AuditLogEntry]:
    rows = db.get_recent_audits(limit=limit, endpoint=endpoint, cell_id=cell_id)
    return [AuditLogEntry(**r) for r in rows]


@router.get("/moats/summary")
def get_moats_summary(
    runtime: EngineRuntime = Depends(get_runtime),
) -> Dict[str, Any]:
    return runtime.get_moats_summary()
