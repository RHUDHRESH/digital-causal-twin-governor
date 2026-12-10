"""Collaborative Multi-Lab, Federated Jev & JEPA Router (/api/v1/collab)."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends

from backend.app.deps import get_runtime
from backend.app.engine_runtime import EngineRuntime

router = APIRouter(prefix="/collab", tags=["Collaborative Fleet & JEPA"])


@router.get("/summary")
def get_collab_summary(runtime: EngineRuntime = Depends(get_runtime)) -> Dict[str, Any]:
    return runtime.get_collab_summary()


@router.get("/overview")
def get_collab_overview(runtime: EngineRuntime = Depends(get_runtime)) -> Dict[str, Any]:
    return runtime.get_collab_summary()


@router.get("/agents")
def get_collab_agents(runtime: EngineRuntime = Depends(get_runtime)) -> Dict[str, Any]:
    agents: List[Dict[str, Any]] = runtime.get_collab_agents()
    return {
        "n_agents": len(agents),
        "agents": agents,
    }


@router.get("/jepa")
def get_collab_jepa(runtime: EngineRuntime = Depends(get_runtime)) -> Dict[str, Any]:
    moat4 = runtime.get_moat4_artifact()
    if moat4 is not None:
        jepa_block = moat4.get("jepa") or moat4.get("battery_jepa") or moat4.get("latent_jepa") or moat4
        return {
            "moat4_loaded": True,
            "source": "moat4_jev_collab_jepa.json",
            "jepa": jepa_block,
        }
    return {
        "moat4_loaded": False,
        "source": "live_lakehouse_runtime",
        "jepa": {
            "status": "standby_awaiting_moat4_artifact",
            "latent_manifold_dims": 5,
            "ood_manifold_features": [
                "v_max_v",
                "v_mean_discharge_v",
                "dqdv_peak_v",
                "dqdv_ah_norm",
                "dqdv_am_norm",
            ],
            "mahalanobis_threshold": round(float(runtime.laya_ood_gate.mahal_threshold_), 4),  # type: ignore[union-attr]
            "cells_indexed": int(len(runtime.cells_df)),
        },
    }
