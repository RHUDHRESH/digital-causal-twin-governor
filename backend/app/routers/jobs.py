"""Async Background Verification & Experiment Jobs Router (/api/v1/jobs)."""

from __future__ import annotations

import subprocess
import sys
import uuid
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query

from backend.app.config import Settings
from backend.app.database import DCTGDatabase, utc_now_iso
from backend.app.deps import get_app_settings, get_db, get_runtime
from backend.app.engine_runtime import EngineRuntime
from backend.app.schemas import JobResponse, VerifyJobRequest

router = APIRouter(prefix="/jobs", tags=["Background Verification Jobs"])


def _execute_verify_job(
    job_id: str,
    mode: str,
    db: DCTGDatabase,
    runtime: EngineRuntime,
    settings: Settings,
) -> None:
    db.update_job(job_id, status="running", progress_pct=15.0, started_at=utc_now_iso())
    try:
        quick_res = runtime.run_quick_verification()
        if mode == "full_adversarial":
            db.update_job(job_id, progress_pct=45.0)
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "tests/test_dctg_adversarial.py"],
                cwd=str(settings.project_root),
                capture_output=True,
                text=True,
                timeout=120,
            )
            summary = {
                "mode": mode,
                "quick_checks": quick_res,
                "adversarial_exit_code": proc.returncode,
                "all_passed": bool(quick_res["all_passed"] and proc.returncode == 0),
                "stderr_tail": proc.stderr[-800:],
            }
        else:
            summary = {
                "mode": mode,
                **quick_res,
            }

        db.update_job(
            job_id,
            status="completed" if summary["all_passed"] else "failed",
            progress_pct=100.0,
            summary=summary,
            error_message=None if summary["all_passed"] else "Verification checks failed.",
            completed_at=utc_now_iso(),
        )
    except Exception as exc:
        db.update_job(
            job_id,
            status="failed",
            progress_pct=100.0,
            error_message=f"{type(exc).__name__}: {exc}",
            completed_at=utc_now_iso(),
        )


@router.get("", response_model=List[JobResponse])
def list_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    status: Optional[str] = Query(default=None, pattern="^(queued|running|completed|failed)$"),
    db: DCTGDatabase = Depends(get_db),
) -> List[JobResponse]:
    rows = db.list_jobs(limit=limit, status=status)
    return [JobResponse(**r) for r in rows]


@router.get("/{job_id}", response_model=JobResponse)
def get_job(
    job_id: str,
    db: DCTGDatabase = Depends(get_db),
) -> JobResponse:
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return JobResponse(**job)


@router.post("/verify", response_model=JobResponse, status_code=202)
def launch_verify_job(
    req: VerifyJobRequest,
    background_tasks: BackgroundTasks,
    db: DCTGDatabase = Depends(get_db),
    runtime: EngineRuntime = Depends(get_runtime),
    settings: Settings = Depends(get_app_settings),
) -> JobResponse:
    integrity = runtime.verify_artifact_integrity()
    if not integrity["artifact_sha256_integrity"]:
        raise HTTPException(status_code=409, detail=integrity)
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    job = db.create_job(job_id=job_id, job_type=f"verify_{req.mode}", params=req.model_dump())
    background_tasks.add_task(_execute_verify_job, job_id, req.mode, db, runtime, settings)
    return JobResponse(**job)
