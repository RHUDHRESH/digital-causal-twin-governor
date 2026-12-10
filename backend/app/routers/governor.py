"""Moat 3 Active Governor & Cooperative Fleet Power Router (/api/v1/governor)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends

from backend.app.database import DCTGDatabase
from backend.app.deps import get_db, get_request_id, get_runtime
from backend.app.engine_runtime import EngineRuntime
from backend.app.schemas import (
    ChargePlanRequest,
    ChargePlanResponse,
    FleetNegotiateRequest,
    FleetNegotiateResponse,
    OEDProbeRequest,
    OEDProbeResponse,
)

router = APIRouter(prefix="/governor", tags=["Active Governor & Fleet"])


@router.post("/oed-probe", response_model=OEDProbeResponse)
def compute_oed_probe(
    req: OEDProbeRequest,
    request_id: str = Depends(get_request_id),
    db: DCTGDatabase = Depends(get_db),
    runtime: EngineRuntime = Depends(get_runtime),
) -> OEDProbeResponse:
    res = runtime.evaluate_oed_probe(req)
    plan_id = f"oed_{uuid.uuid4().hex[:12]}"
    created_at = db.save_governor_plan(
        plan_id=plan_id,
        request_id=request_id,
        plan_type="oed_probe",
        cell_id=req.cell_id,
        request_payload=req.model_dump(),
        result_payload=res,
    )
    return OEDProbeResponse(
        plan_id=plan_id,
        request_id=request_id,
        created_at=created_at,
        **res,
    )


@router.post("/charge-plan", response_model=ChargePlanResponse)
def synthesize_charge_plan(
    req: ChargePlanRequest,
    request_id: str = Depends(get_request_id),
    db: DCTGDatabase = Depends(get_db),
    runtime: EngineRuntime = Depends(get_runtime),
) -> ChargePlanResponse:
    res = runtime.synthesize_charge_plan(req)
    plan_id = f"chg_{uuid.uuid4().hex[:12]}"
    created_at = db.save_governor_plan(
        plan_id=plan_id,
        request_id=request_id,
        plan_type="charge_plan",
        cell_id=req.cell_id,
        request_payload=req.model_dump(),
        result_payload=res,
    )
    return ChargePlanResponse(
        plan_id=plan_id,
        request_id=request_id,
        created_at=created_at,
        **res,
    )


@router.post("/fleet-negotiate", response_model=FleetNegotiateResponse)
def negotiate_fleet(
    req: FleetNegotiateRequest,
    request_id: str = Depends(get_request_id),
    db: DCTGDatabase = Depends(get_db),
    runtime: EngineRuntime = Depends(get_runtime),
) -> FleetNegotiateResponse:
    res = runtime.negotiate_fleet_power(req)
    plan_id = f"flt_{uuid.uuid4().hex[:12]}"
    serializable = {
        **res,
        "allocations": [
            {**a, "jev_action": a["jev_action"].value} for a in res["allocations"]
        ],
    }
    created_at = db.save_governor_plan(
        plan_id=plan_id,
        request_id=request_id,
        plan_type="fleet_negotiate",
        cell_id=req.hub_id,
        request_payload=req.model_dump(),
        result_payload=serializable,
    )
    return FleetNegotiateResponse(
        plan_id=plan_id,
        request_id=request_id,
        created_at=created_at,
        **res,
    )
