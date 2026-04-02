"""
main.py — AssetSense FastAPI inference service.

Serves the trained VAE-LSTM anomaly detection model over HTTP.
All configuration is loaded from configs/config.yaml, models/threshold.txt,
and models/training_report.json at startup — nothing is hardcoded here.

Run from the project root:
    python src/api/main.py
"""

import sys
import json
import time
import yaml
import joblib
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List

# Allow imports from project root regardless of working directory
sys.path.append(str(Path(__file__).resolve().parents[2]))

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, field_validator

from prometheus_client import (
    Counter, Histogram, generate_latest,
    CONTENT_TYPE_LATEST, REGISTRY,
)

from src.models.vae_lstm import VAE_LSTM


# ─────────────────────────────────────────────────────────────────────────────
# Prometheus metrics
#
# Defined at module level so they are created once per process.
# Using process-level counters means they survive individual request failures
# and give accurate lifetime totals to the monitoring dashboard.
#
# The _get_or_create helpers guard against duplicate-registration errors when
# uvicorn's reloader forks the process and re-imports this module — without
# this guard the second import raises ValueError and the worker dies before
# serving a single request.
# ─────────────────────────────────────────────────────────────────────────────

def _get_or_create(metric_class, name, doc, **kwargs):
    """Return existing collector if already registered, else create a new one."""
    try:
        return metric_class(name, doc, **kwargs)
    except ValueError:
        # Already registered — retrieve it from the global registry
        return REGISTRY._names_to_collectors.get(name) or \
               REGISTRY._names_to_collectors.get(name + "_total")


# Total requests per endpoint — tells us traffic volume and which endpoints are used
REQUESTS_TOTAL = _get_or_create(
    Counter,
    "assetsense_requests_total",
    "Total HTTP requests handled",
    labelnames=["endpoint"],
)

# Latency histogram — reveals p50/p95/p99 latency per endpoint
LATENCY = _get_or_create(
    Histogram,
    "assetsense_prediction_latency_seconds",
    "End-to-end prediction latency in seconds",
    labelnames=["endpoint"],
)

# Anomaly score distribution — shows whether the fleet is drifting toward
# higher scores over time; a sudden shift toward bucket 0.8-1.0 is a fleet alert
SCORE_HISTOGRAM = _get_or_create(
    Histogram,
    "assetsense_anomaly_score_observed",
    "Distribution of normalised anomaly scores (0-1)",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

# Critical alert counter — the business KPI. If this rises faster than expected
# it means either a real failure wave or the threshold needs recalibration
CRITICAL_ALERTS = _get_or_create(
    Counter,
    "assetsense_critical_alerts_total",
    "Total predictions classified as critical",
)


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────────────────────────────────────

class SensorWindow(BaseModel):
    """
    One inference request = one engine's most recent 30 cycles of sensor data.
    sequence is a 2-D list: 30 rows × 14 sensor values.
    The values must already be in the same scale as the training data
    (MinMax scaled to [0,1] using the production scaler — the /predict endpoint
    applies the scaler itself, so callers send raw sensor readings).
    """
    engine_id: str
    sequence: List[List[float]]  # 30 rows × 14 sensor values

    @field_validator("sequence")
    @classmethod
    def validate_shape(cls, v: List[List[float]]) -> List[List[float]]:
        if len(v) != 30:
            raise ValueError(
                f"sequence must have exactly 30 timesteps, got {len(v)}"
            )
        for i, row in enumerate(v):
            if len(row) != 14:
                raise ValueError(
                    f"timestep {i} has {len(row)} values, expected 14"
                )
        return v


class PredictionResponse(BaseModel):
    engine_id: str
    anomaly_score: float    # normalised: raw_error / threshold, capped at 1.0
    health_status: str      # "healthy" / "warning" / "critical"
    raw_error: float        # raw MSE reconstruction error from the VAE
    threshold: float        # threshold used for this prediction
    inference_ms: float     # wall-clock time from request receipt to response


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
    count: int
    total_ms: float


# ─────────────────────────────────────────────────────────────────────────────
# Startup / shutdown — load all heavy artefacts once
#
# FastAPI's lifespan context runs once at startup before any request is served.
# We load the model, scaler, threshold, config, and report into app.state so
# every request handler can access them without re-loading from disk.
#
# This is critical for latency: loading a PyTorch model from disk takes ~200ms.
# Doing it per-request would make the API unusable at any non-trivial traffic.
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all artefacts at startup; release GPU memory at shutdown."""

    cfg_path     = Path("configs/config.yaml")
    models_dir   = Path("models")
    processed    = Path("data/processed")

    # Config — read first, all other paths come from it
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    data_cfg    = cfg["data"]
    model_cfg   = cfg["model"]
    inf_cfg     = cfg["inference"]
    n_sensors   = len(data_cfg["keep_sensors"])
    seq_len     = data_cfg["sequence_length"]
    keep_sensors = data_cfg["keep_sensors"]

    # Device selection — prefer GPU for throughput; CPU is the fallback
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model weights — loaded once, kept on the chosen device
    model = VAE_LSTM(input_dim=n_sensors, seq_len=seq_len)
    model.load_state_dict(
        torch.load(models_dir / "best_vae_lstm.pth", map_location=device)
    )
    model.to(device)
    model.eval()

    # Scaler — must be the identical object fitted during preprocessing.
    # Never refit here: the production scaler defines the feature scale.
    scaler = joblib.load(processed / "scaler.pkl")

    # Threshold — single float written by the training pipeline at the
    # configured percentile of training anomaly scores
    threshold = float((models_dir / "threshold.txt").read_text().strip())

    # Training report — read once; used by /health and /model/info
    report = json.loads((models_dir / "training_report.json").read_text())

    # Health level boundaries — from config so they can be tuned without
    # touching code: e.g. tightening "warning" range raises sensitivity
    health_levels = inf_cfg["health_levels"]

    # Store everything in app.state — shared across all requests
    app.state.cfg           = cfg
    app.state.device        = device
    app.state.model         = model
    app.state.scaler        = scaler
    app.state.threshold     = threshold
    app.state.report        = report
    app.state.keep_sensors  = keep_sensors
    app.state.health_levels = health_levels

    val_auc  = report["anomaly_detection"]["auc_roc"]
    test_auc = report.get("test_evaluation", {}).get("auc_roc", "n/a")
    print(
        f"[AssetSense] Model loaded | "
        f"threshold={threshold:.6f} | "
        f"val_AUC={val_auc} | "
        f"test_AUC={test_auc} | "
        f"device={device}"
    )

    yield   # — API is live and serving requests from here —

    # Shutdown: free GPU memory cleanly
    del app.state.model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AssetSense API",
    description="VAE-LSTM anomaly detection for equipment health monitoring.",
    version="1.0.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared inference helper
#
# Extracted so both /predict and /predict/batch use identical logic.
# Taking the scaler and model from app.state ensures we always use the exact
# same objects that were loaded at startup — no accidental refitting or
# re-instantiation between requests.
# ─────────────────────────────────────────────────────────────────────────────

def _run_inference(
    raw_sequences: np.ndarray,      # (N, 30, 14) unscaled sensor values
    engine_ids:    List[str],
    app_state,
) -> List[PredictionResponse]:
    """Scale → tensorise → score → classify → return PredictionResponse list."""

    N = len(raw_sequences)
    t0 = time.perf_counter()

    # Scale: reshape to (N*30, 14), transform, reshape back to (N, 30, 14).
    # We must use the same scaler that was fitted on healthy training rows —
    # applying a different scale would shift all sensor values and invalidate
    # every comparison against the learned healthy distribution.
    flat    = raw_sequences.reshape(-1, raw_sequences.shape[-1])
    scaled  = app_state.scaler.transform(flat).reshape(N, 30, 14)

    # Inference: single forward pass for the entire batch
    tensor  = torch.FloatTensor(scaled).to(app_state.device)
    with torch.no_grad():
        raw_errors = app_state.model.get_anomaly_score(tensor).cpu().numpy()

    total_ms = (time.perf_counter() - t0) * 1000
    per_ms   = total_ms / N

    responses = []
    for i, (engine_id, raw_error) in enumerate(zip(engine_ids, raw_errors)):
        raw_error = float(raw_error)

        # Normalise: 0.0 = perfect reconstruction, 1.0 = at-or-beyond threshold.
        # Values above threshold are capped at 1.0 so the response is always [0,1].
        anomaly_score = min(raw_error / app_state.threshold, 1.0)

        # Classify using config health_levels — thresholds tunable in config.yaml
        hl = app_state.health_levels
        if anomaly_score <= hl["healthy"][1]:
            health_status = "healthy"
        elif anomaly_score <= hl["warning"][1]:
            health_status = "warning"
        else:
            health_status = "critical"

        # Update Prometheus metrics for this prediction
        SCORE_HISTOGRAM.observe(anomaly_score)
        if health_status == "critical":
            CRITICAL_ALERTS.inc()

        responses.append(PredictionResponse(
            engine_id     = engine_id,
            anomaly_score = round(anomaly_score, 6),
            health_status = health_status,
            raw_error     = round(raw_error, 6),
            threshold     = round(app_state.threshold, 6),
            inference_ms  = round(per_ms, 3),
        ))

    return responses


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint 1 — POST /predict
#
# Single-engine prediction. Validates the 30×14 shape, scales, scores, and
# returns the health classification in one round-trip.
# Expected latency: < 10ms on GPU, < 50ms on CPU.
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictionResponse)
async def predict(window: SensorWindow):
    REQUESTS_TOTAL.labels(endpoint="/predict").inc()
    t_start = time.perf_counter()

    try:
        raw = np.array(window.sequence, dtype=np.float32)[np.newaxis]   # (1, 30, 14)
        result = _run_inference(raw, [window.engine_id], app.state)[0]

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    LATENCY.labels(endpoint="/predict").observe(time.perf_counter() - t_start)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint 2 — POST /predict/batch
#
# Multi-engine batch prediction. All sequences are stacked into a single
# tensor and processed in one GPU forward pass — this is ~10× faster than
# calling /predict in a loop because CUDA is highly parallel and the overhead
# of individual kernel launches dominates at small batch sizes.
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(windows: List[SensorWindow]):
    if not windows:
        raise HTTPException(status_code=400, detail="Request body must contain at least one window.")

    REQUESTS_TOTAL.labels(endpoint="/predict/batch").inc()
    t_start = time.perf_counter()

    try:
        raw_sequences = np.array(
            [w.sequence for w in windows], dtype=np.float32
        )   # (N, 30, 14)
        engine_ids = [w.engine_id for w in windows]
        predictions = _run_inference(raw_sequences, engine_ids, app.state)

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch inference error: {exc}")

    total_ms = (time.perf_counter() - t_start) * 1000
    LATENCY.labels(endpoint="/predict/batch").observe(total_ms / 1000)

    return BatchResponse(
        predictions=predictions,
        count=len(predictions),
        total_ms=round(total_ms, 3),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint 3 — GET /health
#
# Liveness + model quality check in one call. Returns the key metrics that
# an ops dashboard or load balancer needs to decide whether this instance is
# healthy and serving reliable predictions. All values come from the
# training_report.json written at train/eval time — never recomputed here.
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    REQUESTS_TOTAL.labels(endpoint="/health").inc()
    try:
        report = app.state.report
        bm     = report.get("business_metrics", {})
        te     = report.get("test_evaluation", {})

        return {
            "status":                 "ok",
            "model_loaded":           True,
            "threshold":              app.state.threshold,
            "val_auc_roc":            report["anomaly_detection"]["auc_roc"],
            "test_auc_roc":           te.get("auc_roc"),
            "early_detection_cycles": bm.get("early_detection_cycles"),
            "false_positive_rate_pct": te.get("false_positive_rate",
                                               bm.get("false_positive_rate_pct")),
            "false_negative_rate_pct": te.get("false_negative_rate",
                                               bm.get("false_negative_rate_pct")),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Health check error: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint 4 — GET /model/info
#
# Returns the full training_report.json verbatim. Used by the monitoring
# dashboard to display all training/eval metrics without a separate data store.
# Returning the file as-is means the dashboard automatically picks up new
# sections (e.g. retraining runs) without an API change.
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/model/info")
async def model_info():
    REQUESTS_TOTAL.labels(endpoint="/model/info").inc()
    try:
        return app.state.report
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model info error: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Endpoint 5 — GET /metrics
#
# Prometheus scrape endpoint. Returns all registered metrics in the standard
# text exposition format. The monitoring stack polls this URL on a configurable
# interval (typically 15s) to collect time-series data for dashboards and alerts.
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    REQUESTS_TOTAL.labels(endpoint="/metrics").inc()
    return PlainTextResponse(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
