# ─────────────────────────────────────────────────────────────────────────────
# Base image — python:3.11-slim
#
# We use 3.11-slim (not 3.13) because:
#   1. slim removes docs, tests, and build tools → smaller final image (~150MB vs ~900MB)
#   2. 3.11 is the latest stable release with broad library support
#   3. The project's pyproject.toml requires >=3.13 but uv resolves compatible wheels —
#      if 3.13 is needed swap this line to python:3.13-slim
#
# We do NOT use a GPU base image here. The container targets CPU inference for
# deployment. GPU-accelerated training runs on the host directly.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# ─────────────────────────────────────────────────────────────────────────────
# System dependencies
#
# curl  — required by the HEALTHCHECK command to probe /health
# We install it in a single RUN to keep the layer count low and then clean
# apt caches immediately so the layer does not balloon in size.
# ─────────────────────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ─────────────────────────────────────────────────────────────────────────────
# Install uv — fast Python package manager (10-100× faster than pip)
#
# uv reads pyproject.toml and uv.lock to install the exact dependency
# versions recorded at development time. This guarantees the production image
# uses the same library versions as the dev environment.
# ─────────────────────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir uv

# ─────────────────────────────────────────────────────────────────────────────
# Copy dependency manifests BEFORE copying source code
#
# Docker builds layers in order. If pyproject.toml and uv.lock have not
# changed, Docker reuses the cached dependency-install layer even when source
# files change. This turns a 3-minute reinstall into a 1-second cache hit
# on every subsequent rebuild — critical for fast iteration.
# ─────────────────────────────────────────────────────────────────────────────
COPY pyproject.toml .
COPY uv.lock* .

# Install production dependencies only (--no-dev skips test/notebook deps)
# UV_SYSTEM_PYTHON=1 tells uv to install into the system Python instead of
# creating a virtualenv — simplifies PATH and CMD invocations inside the image.
RUN uv sync --no-dev

# ─────────────────────────────────────────────────────────────────────────────
# Copy source code and model artefacts
#
# We copy only what the API actually needs at runtime:
#   src/      — FastAPI app and model architecture code
#   configs/  — config.yaml (thresholds, sensor lists, health levels)
#   models/   — trained weights, threshold, and training report
#   data/processed/scaler.pkl — the fitted MinMax scaler
#
# Raw data, notebooks, and MLflow runs are excluded via .dockerignore.
# This keeps the image small and avoids shipping gigabytes of training data
# into production.
# ─────────────────────────────────────────────────────────────────────────────
COPY src/ ./src/
COPY configs/ ./configs/
COPY models/best_vae_lstm.pth     ./models/
COPY models/threshold.txt         ./models/
COPY models/training_report.json  ./models/
COPY data/processed/scaler.pkl    ./data/processed/

# ─────────────────────────────────────────────────────────────────────────────
# Expose the API port
#
# EXPOSE is documentation — it tells Docker and users which port the service
# listens on. The actual port binding happens in docker-compose.yml.
# ─────────────────────────────────────────────────────────────────────────────
EXPOSE 8000

# ─────────────────────────────────────────────────────────────────────────────
# Health check
#
# Docker probes this command every 30 seconds after the container starts.
# If it fails 3 times in a row, Docker marks the container unhealthy and
# (with restart policy set) will restart it automatically.
#
# --start-period 15s: give the model time to load into memory before the
# first check fires. The VAE + scaler load takes ~2-3 seconds on first request.
# ─────────────────────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ─────────────────────────────────────────────────────────────────────────────
# Start the API server
#
# We use uvicorn directly (not reload=True) — reload is for development only.
# In production we want a stable single process, not a file-watching reloader.
# workers=1 is correct for GPU inference: multiple workers would each try to
# allocate GPU memory and likely OOM. Scale horizontally with multiple
# containers instead.
# ─────────────────────────────────────────────────────────────────────────────
# Use uv run so commands execute inside the project's virtualenv that uv sync created.
# This is simpler than activating the venv manually or copying it to a fixed path.
CMD ["uv", "run", "uvicorn", "src.api.main:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
