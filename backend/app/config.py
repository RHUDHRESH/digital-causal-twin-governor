"""Centralized typed configuration for the DCTG FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"


def _parse_csv(val: str) -> List[str]:
    return [item.strip() for item in val.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str = "Digital Causal Twin Governor (DCTG) API"
    api_version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    environment: str = field(default_factory=lambda: os.getenv("DCTG_ENV", "production"))

    project_root: Path = PROJECT_ROOT
    backend_dir: Path = BACKEND_DIR
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("DCTG_DB_PATH", str(BACKEND_DIR / "dctg.db")))
    )
    model_cache_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("DCTG_MODEL_CACHE_PATH", str(BACKEND_DIR / "model_cache.joblib"))
        )
    )
    data_dir: Path = PROJECT_ROOT / "data" / "consolidated"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    experiments_dir: Path = PROJECT_ROOT / "artifacts" / "experiments"
    workbench_dir: Path = PROJECT_ROOT / "workbench"

    cors_origins: List[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("DCTG_CORS_ORIGINS", "*"))
    )

    # Conformal, OOD, and Safety Defaults
    conformal_alpha: float = 0.10
    ood_z_threshold: float = 4.5
    max_thermal_safe_c: float = 48.0
    plating_risk_phi_mv: float = -100.0
    byzantine_z_threshold: float = 3.5
    fisher_crlb_trigger_pct: float = 10.0

    # Operational limits
    max_cycle_points: int = 5000
    default_page_limit: int = 50
    max_page_limit: int = 500
    rate_limit_rpm: int = 6000
    sqlite_busy_timeout_ms: int = 5000


def get_settings() -> Settings:
    return Settings()
