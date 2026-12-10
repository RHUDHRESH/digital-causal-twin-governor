"""
Production SQLite Persistence Layer for the Digital Causal Twin Governor (DCTG).

Features:
- WAL journal mode + synchronous=NORMAL + busy_timeout=5000ms + foreign_keys=ON.
- Indexed tables:
    1. cells                (auto-seeded from all 133 real cells in cells_summary.parquet)
    2. telemetry_ingests    (live cell telemetry writes + computed SOH/OOD/Jev verdicts)
    3. inference_audit_log  (immutable audit log of every SOH/EOL/Jev call)
    4. governor_plans       (persisted Fisher-OED, counterfactual charging, and fleet plans)
    5. experiment_jobs      (async background verification & experiment job queue)
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _clean_num(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _clean_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else int(round(f))
    except (TypeError, ValueError):
        return None


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cells (
    cell_id TEXT PRIMARY KEY,
    raw_cell_id TEXT NOT NULL,
    source_dataset TEXT NOT NULL,
    chemistry TEXT NOT NULL,
    form_factor TEXT NOT NULL,
    nominal_capacity_ah REAL NOT NULL,
    initial_capacity_ah REAL,
    ambient_temp_c REAL NOT NULL,
    dod REAL,
    n_raw_cycles INTEGER NOT NULL,
    n_valid_cycles INTEGER NOT NULL,
    n_dropped_cycles INTEGER NOT NULL DEFAULT 0,
    soh_initial REAL,
    soh_min REAL,
    soh_final REAL,
    observed_eol80_cycle REAL,
    official_life_label REAL,
    cycle_life_eol80 REAL,
    is_censored INTEGER NOT NULL DEFAULT 0,
    eol_source TEXT,
    temp_is_measured INTEGER NOT NULL DEFAULT 0,
    temp_mean_overall_c REAL,
    temp_max_overall_c REAL,
    ir_coverage_pct REAL,
    ir_early_ohm REAL,
    ir_late_ohm REAL,
    dqdv_peak_v_early REAL,
    dqdv_peak_v_late REAL,
    dqdv_peak_height_early REAL,
    dqdv_peak_height_late REAL,
    ce_median REAL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cells_chemistry ON cells(chemistry);
CREATE INDEX IF NOT EXISTS idx_cells_source ON cells(source_dataset);
CREATE INDEX IF NOT EXISTS idx_cells_temp ON cells(ambient_temp_c);

CREATE TABLE IF NOT EXISTS telemetry_ingests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    cell_id TEXT NOT NULL,
    cycle_index INTEGER NOT NULL,
    voltage_v REAL NOT NULL,
    temp_c REAL NOT NULL,
    internal_resistance_ohm REAL,
    c_rate REAL,
    predicted_soh REAL NOT NULL,
    soh_lower REAL NOT NULL,
    soh_upper REAL NOT NULL,
    ood_distance REAL NOT NULL,
    abstained INTEGER NOT NULL DEFAULT 0,
    directive TEXT NOT NULL,
    jev_action TEXT NOT NULL,
    jev_confidence REAL NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (cell_id) REFERENCES cells(cell_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_telemetry_cell_time ON telemetry_ingests(cell_id, created_at DESC);

CREATE TABLE IF NOT EXISTS inference_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    cell_id TEXT,
    chemistry TEXT,
    latency_ms REAL NOT NULL,
    predicted_soh REAL,
    lower_bound REAL,
    upper_bound REAL,
    ood_distance REAL,
    ood_threshold REAL,
    abstained INTEGER NOT NULL DEFAULT 0,
    directive TEXT,
    jev_action TEXT,
    jev_confidence REAL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_created ON inference_audit_log(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_cell ON inference_audit_log(cell_id);
CREATE INDEX IF NOT EXISTS idx_audit_endpoint ON inference_audit_log(endpoint);
CREATE INDEX IF NOT EXISTS idx_audit_action ON inference_audit_log(jev_action);

CREATE TABLE IF NOT EXISTS governor_plans (
    plan_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    plan_type TEXT NOT NULL,
    cell_id TEXT,
    request_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_plans_type_time ON governor_plans(plan_type, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_plans_cell ON governor_plans(cell_id);

CREATE TABLE IF NOT EXISTS experiment_jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    progress_pct REAL NOT NULL DEFAULT 0.0,
    params_json TEXT NOT NULL DEFAULT '{}',
    summary_json TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_time ON experiment_jobs(status, created_at DESC);
"""


class DCTGDatabase:
    """Thread-safe SQLite repository with WAL mode and strict schema guarantees."""

    def __init__(self, db_path: Path, busy_timeout_ms: int = 5000):
        self.db_path = Path(db_path)
        self.busy_timeout_ms = int(busy_timeout_ms)
        self._write_lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=self.busy_timeout_ms / 1000.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms};")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._write_lock, self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def seed_cells_from_dataframe(self, cells_df: pd.DataFrame) -> int:
        """Idempotently upsert all real cells from cells_summary.parquet into SQLite."""
        now = utc_now_iso()
        rows: List[Tuple[Any, ...]] = []
        for rec in cells_df.to_dict(orient="records"):
            rows.append(
                (
                    str(rec["cell_id"]),
                    str(rec.get("raw_cell_id", rec["cell_id"])),
                    str(rec["source_dataset"]),
                    str(rec["chemistry"]),
                    str(rec.get("form_factor", "18650")),
                    float(rec["nominal_capacity_ah"]),
                    _clean_num(rec.get("initial_capacity_ah")),
                    float(rec["ambient_temp_c"]),
                    _clean_num(rec.get("dod")),
                    int(rec.get("n_raw_cycles", rec.get("n_valid_cycles", 0))),
                    int(rec.get("n_valid_cycles", 0)),
                    int(rec.get("n_dropped_cycles", 0)),
                    _clean_num(rec.get("soh_initial")),
                    _clean_num(rec.get("soh_min")),
                    _clean_num(rec.get("soh_final")),
                    _clean_num(rec.get("observed_eol80_cycle")),
                    _clean_num(rec.get("official_life_label")),
                    _clean_num(rec.get("cycle_life_eol80")),
                    1 if bool(rec.get("is_censored", False)) else 0,
                    None if pd.isna(rec.get("eol_source")) else str(rec.get("eol_source")),
                    1 if bool(rec.get("temp_is_measured", False)) else 0,
                    _clean_num(rec.get("temp_mean_overall_c")),
                    _clean_num(rec.get("temp_max_overall_c")),
                    _clean_num(rec.get("ir_coverage_pct")),
                    _clean_num(rec.get("ir_early_ohm")),
                    _clean_num(rec.get("ir_late_ohm")),
                    _clean_num(rec.get("dqdv_peak_v_early")),
                    _clean_num(rec.get("dqdv_peak_v_late")),
                    _clean_num(rec.get("dqdv_peak_height_early")),
                    _clean_num(rec.get("dqdv_peak_height_late")),
                    _clean_num(rec.get("ce_median")),
                    now,
                )
            )

        sql = """
        INSERT INTO cells (
            cell_id, raw_cell_id, source_dataset, chemistry, form_factor,
            nominal_capacity_ah, initial_capacity_ah, ambient_temp_c, dod,
            n_raw_cycles, n_valid_cycles, n_dropped_cycles,
            soh_initial, soh_min, soh_final,
            observed_eol80_cycle, official_life_label, cycle_life_eol80,
            is_censored, eol_source, temp_is_measured,
            temp_mean_overall_c, temp_max_overall_c, ir_coverage_pct,
            ir_early_ohm, ir_late_ohm,
            dqdv_peak_v_early, dqdv_peak_v_late,
            dqdv_peak_height_early, dqdv_peak_height_late,
            ce_median, updated_at
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        ON CONFLICT(cell_id) DO UPDATE SET
            raw_cell_id=excluded.raw_cell_id,
            source_dataset=excluded.source_dataset,
            chemistry=excluded.chemistry,
            form_factor=excluded.form_factor,
            nominal_capacity_ah=excluded.nominal_capacity_ah,
            initial_capacity_ah=excluded.initial_capacity_ah,
            ambient_temp_c=excluded.ambient_temp_c,
            dod=excluded.dod,
            n_raw_cycles=excluded.n_raw_cycles,
            n_valid_cycles=excluded.n_valid_cycles,
            n_dropped_cycles=excluded.n_dropped_cycles,
            soh_initial=excluded.soh_initial,
            soh_min=excluded.soh_min,
            soh_final=excluded.soh_final,
            observed_eol80_cycle=excluded.observed_eol80_cycle,
            official_life_label=excluded.official_life_label,
            cycle_life_eol80=excluded.cycle_life_eol80,
            is_censored=excluded.is_censored,
            eol_source=excluded.eol_source,
            temp_is_measured=excluded.temp_is_measured,
            temp_mean_overall_c=excluded.temp_mean_overall_c,
            temp_max_overall_c=excluded.temp_max_overall_c,
            ir_coverage_pct=excluded.ir_coverage_pct,
            ir_early_ohm=excluded.ir_early_ohm,
            ir_late_ohm=excluded.ir_late_ohm,
            dqdv_peak_v_early=excluded.dqdv_peak_v_early,
            dqdv_peak_v_late=excluded.dqdv_peak_v_late,
            dqdv_peak_height_early=excluded.dqdv_peak_height_early,
            dqdv_peak_height_late=excluded.dqdv_peak_height_late,
            ce_median=excluded.ce_median,
            updated_at=excluded.updated_at
        """
        with self._write_lock, self.connect() as conn:
            conn.executemany(sql, rows)
            count = conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0]
        return int(count)

    # ------------------------------------------------------------------
    # Cells queries
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_cell(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["is_censored"] = bool(d["is_censored"])
        d["temp_is_measured"] = bool(d["temp_is_measured"])
        return d

    def list_cells(
        self,
        chemistry: Optional[str] = None,
        source_dataset: Optional[str] = None,
        min_temp_c: Optional[float] = None,
        max_temp_c: Optional[float] = None,
        search: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        clauses: List[str] = []
        params: List[Any] = []
        if chemistry:
            clauses.append("UPPER(chemistry) = UPPER(?)")
            params.append(chemistry.strip())
        if source_dataset:
            clauses.append("UPPER(source_dataset) = UPPER(?)")
            params.append(source_dataset.strip())
        if min_temp_c is not None:
            clauses.append("ambient_temp_c >= ?")
            params.append(float(min_temp_c))
        if max_temp_c is not None:
            clauses.append("ambient_temp_c <= ?")
            params.append(float(max_temp_c))
        if search:
            clauses.append("(cell_id LIKE ? OR raw_cell_id LIKE ? OR chemistry LIKE ? OR source_dataset LIKE ?)")
            pat = f"%{search.strip()}%"
            params.extend([pat, pat, pat, pat])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) FROM cells {where}", params).fetchone()[0])
            rows = conn.execute(
                f"SELECT * FROM cells {where} ORDER BY source_dataset, chemistry, cell_id LIMIT ? OFFSET ?",
                [*params, int(limit), int(offset)],
            ).fetchall()
        return [self._row_to_cell(r) for r in rows], total

    def get_cell(self, cell_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM cells WHERE cell_id = ?", (cell_id,)).fetchone()
        return self._row_to_cell(row) if row else None

    # ------------------------------------------------------------------
    # Telemetry ingests
    # ------------------------------------------------------------------

    def insert_telemetry(
        self,
        *,
        request_id: str,
        cell_id: str,
        cycle_index: int,
        voltage_v: float,
        temp_c: float,
        internal_resistance_ohm: Optional[float],
        c_rate: Optional[float],
        predicted_soh: float,
        soh_lower: float,
        soh_upper: float,
        ood_distance: float,
        abstained: bool,
        directive: str,
        jev_action: str,
        jev_confidence: float,
        payload: Dict[str, Any],
    ) -> Tuple[int, str]:
        created_at = utc_now_iso()
        with self._write_lock, self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO telemetry_ingests (
                    request_id, cell_id, cycle_index, voltage_v, temp_c,
                    internal_resistance_ohm, c_rate,
                    predicted_soh, soh_lower, soh_upper,
                    ood_distance, abstained, directive,
                    jev_action, jev_confidence, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    cell_id,
                    int(cycle_index),
                    float(voltage_v),
                    float(temp_c),
                    _clean_num(internal_resistance_ohm),
                    _clean_num(c_rate),
                    float(predicted_soh),
                    float(soh_lower),
                    float(soh_upper),
                    float(ood_distance),
                    1 if abstained else 0,
                    directive,
                    jev_action,
                    float(jev_confidence),
                    json.dumps(payload),
                    created_at,
                ),
            )
            return int(cur.lastrowid), created_at

    def get_recent_telemetry(self, cell_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM telemetry_ingests
                WHERE cell_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (cell_id, int(limit)),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["abstained"] = bool(d["abstained"])
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Inference audit log
    # ------------------------------------------------------------------

    def log_inference_audit(
        self,
        *,
        request_id: str,
        endpoint: str,
        cell_id: Optional[str],
        chemistry: Optional[str],
        latency_ms: float,
        predicted_soh: Optional[float] = None,
        lower_bound: Optional[float] = None,
        upper_bound: Optional[float] = None,
        ood_distance: Optional[float] = None,
        ood_threshold: Optional[float] = None,
        abstained: bool = False,
        directive: Optional[str] = None,
        jev_action: Optional[str] = None,
        jev_confidence: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        created_at = utc_now_iso()
        with self._write_lock, self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO inference_audit_log (
                    request_id, endpoint, cell_id, chemistry, latency_ms,
                    predicted_soh, lower_bound, upper_bound,
                    ood_distance, ood_threshold, abstained,
                    directive, jev_action, jev_confidence,
                    metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    endpoint,
                    cell_id,
                    chemistry,
                    float(latency_ms),
                    _clean_num(predicted_soh),
                    _clean_num(lower_bound),
                    _clean_num(upper_bound),
                    _clean_num(ood_distance),
                    _clean_num(ood_threshold),
                    1 if abstained else 0,
                    directive,
                    jev_action,
                    _clean_num(jev_confidence),
                    json.dumps(metadata or {}),
                    created_at,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_audits(
        self,
        limit: int = 50,
        endpoint: Optional[str] = None,
        cell_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if endpoint:
            clauses.append("endpoint = ?")
            params.append(endpoint)
        if cell_id:
            clauses.append("cell_id = ?")
            params.append(cell_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM inference_audit_log {where} ORDER BY id DESC LIMIT ?",
                [*params, int(limit)],
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["abstained"] = bool(d["abstained"])
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Governor plans
    # ------------------------------------------------------------------

    def save_governor_plan(
        self,
        *,
        plan_id: str,
        request_id: str,
        plan_type: str,
        cell_id: Optional[str],
        request_payload: Dict[str, Any],
        result_payload: Dict[str, Any],
    ) -> str:
        created_at = utc_now_iso()
        with self._write_lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO governor_plans (
                    plan_id, request_id, plan_type, cell_id,
                    request_json, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan_id,
                    request_id,
                    plan_type,
                    cell_id,
                    json.dumps(request_payload),
                    json.dumps(result_payload),
                    created_at,
                ),
            )
        return created_at

    def get_recent_governor_plans(
        self,
        plan_type: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        where = "WHERE plan_type = ?" if plan_type else ""
        params = [plan_type, int(limit)] if plan_type else [int(limit)]
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM governor_plans {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["request"] = json.loads(d.pop("request_json"))
            d["result"] = json.loads(d.pop("result_json"))
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Experiment / verification jobs
    # ------------------------------------------------------------------

    def create_job(
        self,
        *,
        job_id: str,
        job_type: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        created_at = utc_now_iso()
        with self._write_lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO experiment_jobs (
                    job_id, job_type, status, progress_pct, params_json, created_at
                ) VALUES (?, ?, 'queued', 0.0, ?, ?)
                """,
                (job_id, job_type, json.dumps(params or {}), created_at),
            )
        job = self.get_job(job_id)
        assert job is not None
        return job

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress_pct: Optional[float] = None,
        summary: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        sets: List[str] = []
        params: List[Any] = []
        if status is not None:
            sets.append("status = ?")
            params.append(status)
        if progress_pct is not None:
            sets.append("progress_pct = ?")
            params.append(float(progress_pct))
        if summary is not None:
            sets.append("summary_json = ?")
            params.append(json.dumps(summary))
        if error_message is not None:
            sets.append("error_message = ?")
            params.append(error_message)
        if started_at is not None:
            sets.append("started_at = ?")
            params.append(started_at)
        if completed_at is not None:
            sets.append("completed_at = ?")
            params.append(completed_at)
        if not sets:
            return self.get_job(job_id)
        params.append(job_id)
        with self._write_lock, self.connect() as conn:
            conn.execute(f"UPDATE experiment_jobs SET {', '.join(sets)} WHERE job_id = ?", params)
        return self.get_job(job_id)

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["params"] = json.loads(d.pop("params_json") or "{}")
        raw_sum = d.pop("summary_json")
        d["summary"] = json.loads(raw_sum) if raw_sum else None
        return d

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM experiment_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 50, status: Optional[str] = None) -> List[Dict[str, Any]]:
        where = "WHERE status = ?" if status else ""
        params = [status, int(limit)] if status else [int(limit)]
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM experiment_jobs {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    # ------------------------------------------------------------------
    # Health & stats
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        with self.connect() as conn:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            counts = {
                "cells": int(conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0]),
                "telemetry_ingests": int(conn.execute("SELECT COUNT(*) FROM telemetry_ingests").fetchone()[0]),
                "inference_audit_log": int(conn.execute("SELECT COUNT(*) FROM inference_audit_log").fetchone()[0]),
                "governor_plans": int(conn.execute("SELECT COUNT(*) FROM governor_plans").fetchone()[0]),
                "experiment_jobs": int(conn.execute("SELECT COUNT(*) FROM experiment_jobs").fetchone()[0]),
            }
            abstain_cnt = int(
                conn.execute("SELECT COUNT(*) FROM inference_audit_log WHERE abstained = 1").fetchone()[0]
            )
            avg_lat = conn.execute("SELECT AVG(latency_ms) FROM inference_audit_log").fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "journal_mode": str(journal_mode),
            "table_counts": counts,
            "total_ood_abstentions": abstain_cnt,
            "avg_logged_inference_latency_ms": round(float(avg_lat), 3) if avg_lat is not None else 0.0,
        }
