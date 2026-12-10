"""FastAPI dependency accessors for database, runtime, settings, and request ID."""

from __future__ import annotations

import uuid
from fastapi import Request

from backend.app.config import Settings
from backend.app.database import DCTGDatabase
from backend.app.engine_runtime import EngineRuntime


def get_db(request: Request) -> DCTGDatabase:
    return request.app.state.db


def get_runtime(request: Request) -> EngineRuntime:
    return request.app.state.runtime


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    if not rid:
        rid = str(uuid.uuid4())
        request.state.request_id = rid
    return rid
