# Production Dockerfile for Digital Causal Twin Governor (DCTG) Backend
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/src \
    DCTG_ENV=production \
    DCTG_DB_PATH=/app/backend/dctg.db \
    DCTG_MODEL_CACHE_PATH=/app/backend/model_cache.joblib

WORKDIR /app

# System libs required by LightGBM / SciPy
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    fastapi uvicorn[standard] pydantic httpx websockets joblib

COPY src ./src
COPY backend ./backend
COPY scripts/start_backend.py ./scripts/start_backend.py
COPY data/consolidated ./data/consolidated
COPY artifacts ./artifacts
COPY workbench ./workbench

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
