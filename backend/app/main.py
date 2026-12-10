"""
FastAPI Entrypoint for the Digital Causal Twin Governor (DCTG) Production Backend.

Serves:
- REST API v1 (/api/v1/*): Cells, Live Telemetry, SOH/EOL Inference, Jev System-One Decisions,
  Moat 3 Fisher-OED & Counterfactual Fast Charging, Multi-EV Fleet Negotiation, Collab/JEPA,
  Async Verification Jobs, Audits, and System Metrics.
- WebSocket (/ws/v1/twin/{cell_id}): Real-time cycle trajectory + Online-ACI conformal bounds
  + Laya-v2 OOD status + Jev System-One actions.
- Static Mounts: /workbench (HTML workbench) and /artifacts (figures & experiment JSONs).
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Deque, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import Settings, get_settings
from backend.app.database import DCTGDatabase, utc_now_iso
from backend.app.engine_runtime import EngineRuntime
from backend.app.routers import cells, collab, governor, inference, jobs, ws
from backend.app.schemas import HealthResponse, ReadyResponse, SystemMetricsResponse


class RuntimeMetrics:
    """Thread-safe in-memory HTTP & WebSocket telemetry metrics."""

    def __init__(self, max_samples: int = 2000):
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.total_requests = 0
        self.active_ws = 0
        self.latencies_ms: Deque[float] = deque(maxlen=max_samples)

    def record_http(self, latency_ms: float) -> None:
        with self._lock:
            self.total_requests += 1
            self.latencies_ms.append(float(latency_ms))

    def inc_ws(self) -> None:
        with self._lock:
            self.active_ws += 1

    def dec_ws(self) -> None:
        with self._lock:
            self.active_ws = max(0, self.active_ws - 1)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            arr = np.asarray(self.latencies_ms, dtype=float)
            avg_ms = float(np.mean(arr)) if len(arr) > 0 else 0.0
            p95_ms = float(np.percentile(arr, 95)) if len(arr) > 0 else 0.0
            return {
                "uptime_seconds": round(time.monotonic() - self.started_at, 2),
                "total_http_requests": int(self.total_requests),
                "avg_http_latency_ms": round(avg_ms, 3),
                "p95_http_latency_ms": round(p95_ms, 3),
                "active_ws_connections": int(self.active_ws),
            }


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = DCTGDatabase(cfg.db_path, busy_timeout_ms=cfg.sqlite_busy_timeout_ms)
        db.init_schema()

        runtime = EngineRuntime(cfg)
        runtime.initialize()
        seeded_count = db.seed_cells_from_dataframe(runtime.cells_df)

        app.state.settings = cfg
        app.state.db = db
        app.state.runtime = runtime
        app.state.metrics = RuntimeMetrics()
        app.state.cells_seeded = seeded_count
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.api_version,
        description=(
            "Industrial-grade physics-informed battery Digital Causal Twin Governor (DCTG) API "
            "combining PyBaMM electrochemical physics, Laya-v2 conformal & Mahalanobis OOD gating, "
            "Jev System-One typed governance, Moat 3 Fisher-OED micro-probing, counterfactual "
            "plating-safe fast charging, and cooperative EV fleet power negotiation."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        metrics: Optional[RuntimeMetrics] = getattr(request.app.state, "metrics", None)
        if metrics is not None:
            metrics.record_http(elapsed_ms)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        rid = getattr(request.state, "request_id", str(uuid.uuid4()))
        safe_errors = jsonable_encoder(
            exc.errors(),
            custom_encoder={Exception: lambda e: str(e)},
        )
        return JSONResponse(
            status_code=422,
            content={
                "error": "physical_or_schema_validation_failed",
                "request_id": rid,
                "detail": safe_errors,
            },
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        rid = getattr(request.state, "request_id", str(uuid.uuid4()))
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": "http_error",
                "request_id": rid,
                "detail": exc.detail,
            },
        )

    # Core operational probes
    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        metrics: RuntimeMetrics = request.app.state.metrics
        return HealthResponse(
            status="ok",
            service=cfg.app_name,
            version=cfg.api_version,
            uptime_seconds=metrics.snapshot()["uptime_seconds"],
            timestamp_utc=utc_now_iso(),
        )

    @app.get("/ready", response_model=ReadyResponse, tags=["System"])
    def ready(request: Request) -> ReadyResponse:
        runtime: EngineRuntime = request.app.state.runtime
        db: DCTGDatabase = request.app.state.db
        db_stats = db.get_stats()
        is_ready = bool(runtime.ready and db_stats["table_counts"]["cells"] > 0)
        return ReadyResponse(
            ready=is_ready,
            model_loaded=runtime.ready,
            cells_seeded=db_stats["table_counts"]["cells"],
            lakehouse_cycles_loaded=int(len(runtime.cycles_df)),
            db_journal_mode=db_stats["journal_mode"],
            ood_threshold=round(float(runtime.laya_ood_gate.mahal_threshold_), 4),  # type: ignore[union-attr]
            moat4_available=runtime.get_moat4_artifact() is not None,
        )

    @app.get(f"{cfg.api_prefix}/system/metrics", response_model=SystemMetricsResponse, tags=["System"])
    def system_metrics(request: Request) -> SystemMetricsResponse:
        runtime: EngineRuntime = request.app.state.runtime
        db: DCTGDatabase = request.app.state.db
        snap = request.app.state.metrics.snapshot()
        return SystemMetricsResponse(
            uptime_seconds=snap["uptime_seconds"],
            total_http_requests=snap["total_http_requests"],
            avg_http_latency_ms=snap["avg_http_latency_ms"],
            p95_http_latency_ms=snap["p95_http_latency_ms"],
            active_ws_connections=snap["active_ws_connections"],
            model_cache_loaded_in_ms=runtime.model_load_ms,
            database=db.get_stats(),
            lakehouse={
                "total_cells": int(len(runtime.cells_df)),
                "total_cycles": int(len(runtime.cycles_df)),
                "chemistries": runtime.cells_df["chemistry"].value_counts().to_dict(),
                "source_datasets": runtime.cells_df["source_dataset"].value_counts().to_dict(),
            },
        )

    # Mount REST v1 routers
    app.include_router(cells.router, prefix=cfg.api_prefix)
    app.include_router(inference.router, prefix=cfg.api_prefix)
    app.include_router(governor.router, prefix=cfg.api_prefix)
    app.include_router(collab.router, prefix=cfg.api_prefix)
    app.include_router(jobs.router, prefix=cfg.api_prefix)

    # Mount WebSocket router
    app.include_router(ws.router)

    # Static mounts for Workbench UI and verified Artifacts
    if cfg.workbench_dir.exists():
        app.mount(
            "/workbench",
            StaticFiles(directory=str(cfg.workbench_dir), html=True),
            name="workbench",
        )
    if cfg.artifacts_dir.exists():
        app.mount(
            "/artifacts",
            StaticFiles(directory=str(cfg.artifacts_dir), html=False),
            name="artifacts",
        )

    return app


app = create_app()
