"""Live Digital Twin WebSocket Telemetry Router (WS /ws/v1/twin/{cell_id})."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from backend.app.engine_runtime import EngineRuntime

router = APIRouter(tags=["Live Digital Twin WebSocket"])


@router.websocket("/ws/v1/twin/{cell_id}")
async def stream_digital_twin(
    websocket: WebSocket,
    cell_id: str,
    max_frames: int = Query(default=25, ge=1, le=500),
    delay_ms: int = Query(default=0, ge=0, le=2000),
) -> None:
    runtime: EngineRuntime = websocket.app.state.runtime
    metrics = websocket.app.state.metrics

    await websocket.accept()
    metrics.inc_ws()
    try:
        frames = runtime.build_ws_twin_frames(cell_id=cell_id, max_frames=max_frames)
        if frames is None:
            await websocket.send_json(
                {
                    "type": "error",
                    "detail": f"Cell '{cell_id}' not found in DCTG lakehouse.",
                }
            )
            await websocket.close(code=1008)
            return

        await websocket.send_json(
            {
                "type": "stream_start",
                "cell_id": cell_id,
                "total_frames": len(frames),
                "conformal_method": "Online-ACI (Gibbs & Candes)",
                "ood_gate": "Laya-v2 5D Mahalanobis",
            }
        )

        for frame in frames:
            await websocket.send_json({"type": "telemetry_frame", **frame})
            if delay_ms > 0:
                await asyncio.sleep(delay_ms / 1000.0)

        await websocket.send_json(
            {
                "type": "stream_complete",
                "cell_id": cell_id,
                "frames_sent": len(frames),
            }
        )
        await websocket.close(code=1000)
    except WebSocketDisconnect:
        pass
    finally:
        metrics.dec_ws()
