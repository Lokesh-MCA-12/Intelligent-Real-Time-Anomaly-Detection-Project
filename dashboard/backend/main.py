"""
dashboard/backend/main.py
==========================
FastAPI dashboard backend for the Intelligent Real-Time Anomaly Detection
platform.

Endpoints
---------
GET  /api/anomalies/recent          – last 50 anomaly alerts
GET  /api/anomalies/stats           – summary statistics
GET  /api/pipeline/health           – Kafka consumer lag, Flink status, throughput
GET  /api/model/status              – model version, accuracy, last retrain date
GET  /api/drift/status              – drift score, drifted features
POST /api/anomalies/{id}/acknowledge – acknowledge an alert
GET  /metrics                       – Prometheus metrics (via prometheus_client)
GET  /health                        – liveness probe
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Path as FPath, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from dashboard.backend.metrics import (
    ANOMALY_DETECTION_TOTAL,
    ANOMALY_SCORE_HISTOGRAM,
    KAFKA_CONSUMER_LAG,
    LLM_EXPLANATION_LATENCY,
    MODEL_DRIFT_SCORE,
    PIPELINE_EVENTS_PER_SECOND,
    RETRAINING_TRIGGERED_TOTAL,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

ALERT_STORE_PATH = Path(os.getenv("ALERT_STORE_PATH", "data/alerts.jsonl"))
DRIFT_REPORTS_DIR = Path(
    os.getenv("EVIDENTLY_REPORTS_DIR", "mlops/evidently/reports")
)
TRIGGER_STATE_FILE = Path(
    os.getenv("TRIGGER_STATE_FILE", "mlops/retraining/trigger_state.json")
)
AUDIT_LOG_FILE = Path(
    os.getenv("AUDIT_LOG_FILE", "mlops/retraining/logs/retrain_audit.jsonl")
)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
KAFKA_JMX_URL = os.getenv("KAFKA_JMX_URL", "http://localhost:8778")
FLINK_API_URL = os.getenv("FLINK_API_URL", "http://localhost:8081")

CORS_ORIGINS: list[str] = json.loads(
    os.getenv(
        "CORS_ORIGINS",
        '["http://localhost:3000","http://localhost:3001","http://grafana:3000","http://localhost:4000"]',
    )
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class AnomalyAlert(BaseModel):
    """Represents a single anomaly detection alert."""

    id: str = Field(..., description="Unique alert identifier")
    sensor_id: str
    timestamp: str
    severity: str  # "low" | "medium" | "high" | "critical"
    anomaly_type: str
    anomaly_score: float
    features: dict[str, float] = Field(default_factory=dict)
    llm_explanation: str = ""
    status: str = "open"  # "open" | "acknowledged" | "resolved"
    acknowledged_by: str | None = None
    acknowledged_at: str | None = None


class AnomalyStats(BaseModel):
    """Aggregated anomaly statistics."""

    total_today: int
    total_this_week: int
    by_severity: dict[str, int]
    by_sensor: dict[str, int]
    by_anomaly_type: dict[str, int]
    avg_anomaly_score_today: float
    trend_last_24h: list[dict[str, Any]]


class PipelineHealth(BaseModel):
    """Pipeline health snapshot."""

    kafka_consumer_lag_total: int
    kafka_consumer_lag_by_topic: dict[str, int]
    flink_jobs: list[dict[str, Any]]
    events_per_second: float
    pipeline_status: str  # "healthy" | "degraded" | "down"
    last_event_timestamp: str | None
    uptime_seconds: float


class ModelStatus(BaseModel):
    """Current model status from MLflow registry."""

    model_name: str
    model_version: str
    stage: str
    accuracy: float
    f1_score: float
    last_retrain_timestamp: str | None
    last_retrain_status: str
    total_retrains: int
    mlflow_run_id: str


class DriftStatus(BaseModel):
    """Current data/model drift status."""

    drift_score: float
    drift_detected: bool
    drifted_features: list[str]
    status_label: str  # "healthy" | "warning" | "critical"
    threshold: float
    latest_run_id: str | None
    timestamp: str | None
    trend_7d: list[dict[str, Any]]


class AcknowledgeRequest(BaseModel):
    """Request body for acknowledging an alert."""

    acknowledged_by: str = Field(..., min_length=1, max_length=100)
    notes: str = ""


class AcknowledgeResponse(BaseModel):
    """Response after acknowledging an alert."""

    alert_id: str
    acknowledged: bool
    acknowledged_by: str
    acknowledged_at: str


# ---------------------------------------------------------------------------
# In-memory alert store (production: replace with PostgreSQL / Redis)
# ---------------------------------------------------------------------------

_alert_store: dict[str, AnomalyAlert] = {}
_start_time: float = time.time()


def _load_alerts_from_disk() -> None:
    """Pre-populate _alert_store from the JSONL alert file on startup."""
    if not ALERT_STORE_PATH.exists():
        logger.info("No alert store file found at %s — starting empty.", ALERT_STORE_PATH)
        return
    count = 0
    with ALERT_STORE_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                alert = AnomalyAlert(**data)
                _alert_store[alert.id] = alert
                count += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping malformed alert line: %s", exc)
    logger.info("Loaded %d alerts from disk.", count)


# ---------------------------------------------------------------------------
# Lifespan context
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup / shutdown lifecycle."""
    logger.info("🚀 Anomaly Detection Dashboard API starting up…")
    ALERT_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _load_alerts_from_disk()
    yield
    logger.info("🛑 Anomaly Detection Dashboard API shutting down.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Anomaly Detection Dashboard API",
    description=(
        "Real-time dashboard backend for the Intelligent Anomaly Detection platform. "
        "Provides anomaly alerts, pipeline health, model status, and drift monitoring."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS — allow Grafana and local dev frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helper: async HTTP client
# ---------------------------------------------------------------------------

async def _get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Fetch JSON from an external service; return empty dict on failure."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("External service call failed (%s): %s", url, exc)
        return {}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_latest_drift_status() -> dict[str, Any]:
    """Load drift status from the reports aggregator."""
    try:
        from mlops.evidently.reports import ReportAggregator

        agg = ReportAggregator(reports_dir=DRIFT_REPORTS_DIR)
        return agg.get_latest_drift_status()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load drift status: %s", exc)
        return {
            "drift_score": 0.0,
            "drift_detected": False,
            "drifted_features": [],
            "status_label": "unknown",
            "threshold": 0.3,
            "latest_run_id": None,
            "timestamp": None,
            "trend_7d": [],
        }


def _load_model_status() -> dict[str, Any]:
    """Load model status from MLflow registry + trigger state file."""
    status: dict[str, Any] = {
        "model_name": os.getenv("REGISTERED_MODEL_NAME", "anomaly_detector"),
        "model_version": "unknown",
        "stage": "unknown",
        "accuracy": 0.0,
        "f1_score": 0.0,
        "last_retrain_timestamp": None,
        "last_retrain_status": "unknown",
        "total_retrains": 0,
        "mlflow_run_id": "",
    }

    # Load trigger state for retrain metadata
    if TRIGGER_STATE_FILE.exists():
        try:
            ts = json.loads(TRIGGER_STATE_FILE.read_text(encoding="utf-8"))
            status["last_retrain_timestamp"] = ts.get("last_retrain_timestamp")
            status["total_retrains"] = ts.get("total_triggers", 0)
        except Exception:  # noqa: BLE001
            pass

    # Load latest audit for model version / F1
    if AUDIT_LOG_FILE.exists():
        try:
            lines = AUDIT_LOG_FILE.read_text(encoding="utf-8").strip().splitlines()
            promoted_lines = [
                json.loads(l) for l in lines if '"status": "promoted"' in l
            ]
            if promoted_lines:
                latest = promoted_lines[-1]
                status["model_version"] = latest.get("model_version", "unknown")
                status["f1_score"] = latest.get("challenger_f1", 0.0)
                status["accuracy"] = latest.get("challenger_f1", 0.0)
                status["last_retrain_status"] = latest.get("status", "unknown")
                status["mlflow_run_id"] = latest.get("mlflow_run_id", "")
        except Exception:  # noqa: BLE001
            pass

    return status


def _recent_alerts(n: int = 50) -> list[AnomalyAlert]:
    """Return the n most recent alerts sorted by timestamp descending."""
    alerts = list(_alert_store.values())
    alerts.sort(key=lambda a: a.timestamp, reverse=True)
    return alerts[:n]


def _compute_anomaly_stats() -> dict[str, Any]:
    """Compute aggregated statistics over the in-memory alert store."""
    now = datetime.now(timezone.utc)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=7)

    by_severity: dict[str, int] = {}
    by_sensor: dict[str, int] = {}
    by_type: dict[str, int] = {}
    today_scores: list[float] = []
    total_today = 0
    total_week = 0

    for alert in _alert_store.values():
        try:
            ts = datetime.fromisoformat(alert.timestamp)
        except ValueError:
            continue

        if ts >= today_start:
            total_today += 1
            today_scores.append(alert.anomaly_score)
            by_severity[alert.severity] = by_severity.get(alert.severity, 0) + 1
            by_sensor[alert.sensor_id] = by_sensor.get(alert.sensor_id, 0) + 1
            by_type[alert.anomaly_type] = by_type.get(alert.anomaly_type, 0) + 1

        if ts >= week_start:
            total_week += 1

    # Hourly trend for last 24 h
    trend: list[dict[str, Any]] = []
    for h in range(23, -1, -1):
        hour_start = today_start - timedelta(hours=h)
        hour_end = hour_start + timedelta(hours=1)
        count = sum(
            1
            for a in _alert_store.values()
            if hour_start
            <= datetime.fromisoformat(a.timestamp).replace(tzinfo=timezone.utc)
            < hour_end
        )
        trend.append(
            {
                "hour": hour_start.strftime("%Y-%m-%dT%H:00:00Z"),
                "count": count,
            }
        )

    return {
        "total_today": total_today,
        "total_this_week": total_week,
        "by_severity": by_severity,
        "by_sensor": by_sensor,
        "by_anomaly_type": by_type,
        "avg_anomaly_score_today": (
            sum(today_scores) / len(today_scores) if today_scores else 0.0
        ),
        "trend_last_24h": trend,
    }


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Infra"])
async def health_check() -> dict[str, str]:
    """Liveness probe endpoint."""
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get(
    "/api/anomalies/recent",
    response_model=list[AnomalyAlert],
    tags=["Anomalies"],
    summary="Get the 50 most recent anomaly alerts",
)
async def get_recent_anomalies() -> list[AnomalyAlert]:
    """
    Return the 50 most recent anomaly alerts from the alert store,
    sorted by timestamp descending. Each alert includes the LLM-generated
    explanation where available.
    """
    alerts = _recent_alerts(n=50)
    # Update Prometheus counter for each unseen alert (idempotent in prod)
    for alert in alerts:
        ANOMALY_DETECTION_TOTAL.labels(
            severity=alert.severity,
            sensor=alert.sensor_id,
            anomaly_type=alert.anomaly_type,
        ).inc(0)  # observe without double-counting
    return alerts


@app.get(
    "/api/anomalies/stats",
    response_model=AnomalyStats,
    tags=["Anomalies"],
    summary="Get aggregated anomaly statistics",
)
async def get_anomaly_stats() -> AnomalyStats:
    """
    Returns summary statistics including:
    - Total alerts today and this week.
    - Breakdown by severity, sensor, and anomaly type.
    - Average anomaly score for today.
    - Hourly trend for the last 24 hours.
    """
    stats = _compute_anomaly_stats()
    return AnomalyStats(**stats)


@app.get(
    "/api/pipeline/health",
    response_model=PipelineHealth,
    tags=["Pipeline"],
    summary="Get Kafka, Flink, and throughput health metrics",
)
async def get_pipeline_health() -> PipelineHealth:
    """
    Aggregates health data from:
    - Kafka JMX exporter (consumer lag per topic).
    - Flink REST API (job status, uptime).
    - Internal throughput gauge.

    Returns a ``PipelineHealth`` snapshot with an overall status classification.
    """
    # Kafka consumer lag
    kafka_data = await _get_json(f"{KAFKA_JMX_URL}/api/jolokia/read/kafka.consumer:type=consumer-fetch-manager-metrics,*")
    lag_by_topic: dict[str, int] = {}
    total_lag = 0
    raw_lag = kafka_data.get("value", {})
    for key, val in raw_lag.items():
        if "records-lag-max" in key:
            topic = key.split(",")[0].replace("client-id=", "")
            lag = int(val) if isinstance(val, (int, float)) else 0
            lag_by_topic[topic] = lag
            total_lag += lag

    KAFKA_CONSUMER_LAG.labels(topic="all").set(total_lag)

    # Flink jobs
    flink_data = await _get_json(f"{FLINK_API_URL}/jobs/overview")
    flink_jobs: list[dict[str, Any]] = flink_data.get("jobs", [])
    for job in flink_jobs:
        job.setdefault("name", "unknown")
        job.setdefault("state", "UNKNOWN")

    # Throughput from internal gauge (read current value)
    throughput = float(PIPELINE_EVENTS_PER_SECOND._value.get())  # type: ignore[attr-defined]

    # Determine overall status
    all_running = all(j.get("state") == "RUNNING" for j in flink_jobs) if flink_jobs else False
    if total_lag > 10_000 or (flink_jobs and not all_running):
        pipeline_status = "degraded"
    elif not flink_jobs:
        pipeline_status = "down"
    else:
        pipeline_status = "healthy"

    uptime = time.time() - _start_time
    last_event_ts = (
        max((a.timestamp for a in _alert_store.values()), default=None)
        if _alert_store
        else None
    )

    return PipelineHealth(
        kafka_consumer_lag_total=total_lag,
        kafka_consumer_lag_by_topic=lag_by_topic,
        flink_jobs=flink_jobs,
        events_per_second=throughput,
        pipeline_status=pipeline_status,
        last_event_timestamp=last_event_ts,
        uptime_seconds=uptime,
    )


@app.get(
    "/api/model/status",
    response_model=ModelStatus,
    tags=["Model"],
    summary="Get current model version and performance metrics",
)
async def get_model_status() -> ModelStatus:
    """
    Retrieves the current Production model's version, F1 score, last retrain
    date, and retraining history from the MLflow registry and audit logs.
    """
    data = _load_model_status()
    return ModelStatus(**data)


@app.get(
    "/api/drift/status",
    response_model=DriftStatus,
    tags=["Drift"],
    summary="Get current data and model drift status",
)
async def get_drift_status() -> DriftStatus:
    """
    Returns the current drift status including:
    - Aggregate drift score.
    - Whether drift is detected above the threshold.
    - List of drifted feature columns.
    - 7-day daily trend.
    - Status label: healthy / warning / critical.
    """
    data = _load_latest_drift_status()
    drift_score = float(data.get("drift_score", 0.0))
    MODEL_DRIFT_SCORE.set(drift_score)
    return DriftStatus(**data)


@app.post(
    "/api/anomalies/{alert_id}/acknowledge",
    response_model=AcknowledgeResponse,
    tags=["Anomalies"],
    summary="Acknowledge an anomaly alert",
    status_code=status.HTTP_200_OK,
)
async def acknowledge_alert(
    alert_id: str = FPath(..., description="UUID of the alert to acknowledge"),
    body: AcknowledgeRequest = ...,
) -> AcknowledgeResponse:
    """
    Mark an anomaly alert as acknowledged.

    Sets the alert ``status`` to ``"acknowledged"`` and records who
    acknowledged it and when.  Returns 404 if the alert_id is not found.
    """
    if alert_id not in _alert_store:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert '{alert_id}' not found.",
        )

    alert = _alert_store[alert_id]
    ack_time = datetime.now(timezone.utc).isoformat()
    alert.status = "acknowledged"
    alert.acknowledged_by = body.acknowledged_by
    alert.acknowledged_at = ack_time

    logger.info(
        "Alert %s acknowledged by %s at %s", alert_id, body.acknowledged_by, ack_time
    )

    return AcknowledgeResponse(
        alert_id=alert_id,
        acknowledged=True,
        acknowledged_by=body.acknowledged_by,
        acknowledged_at=ack_time,
    )


@app.get(
    "/metrics",
    tags=["Infra"],
    summary="Prometheus metrics endpoint",
    response_class=PlainTextResponse,
)
async def prometheus_metrics() -> Response:
    """
    Exposes all registered Prometheus metrics in the text exposition format.
    Scraped by the Prometheus server on a configured interval.
    """
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# ---------------------------------------------------------------------------
# Optional: internal endpoint to ingest alerts (used by Flink/Kafka consumer)
# ---------------------------------------------------------------------------

@app.post(
    "/internal/alerts",
    tags=["Internal"],
    include_in_schema=False,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_alert(alert: AnomalyAlert) -> dict[str, str]:
    """
    Internal endpoint for the anomaly detection pipeline to push alerts.
    Not exposed in the public schema.
    """
    if not alert.id:
        alert.id = str(uuid.uuid4())
    _alert_store[alert.id] = alert

    # Update Prometheus metrics
    ANOMALY_DETECTION_TOTAL.labels(
        severity=alert.severity,
        sensor=alert.sensor_id,
        anomaly_type=alert.anomaly_type,
    ).inc()
    ANOMALY_SCORE_HISTOGRAM.labels(sensor=alert.sensor_id).observe(alert.anomaly_score)

    # Persist to disk
    with ALERT_STORE_PATH.open("a", encoding="utf-8") as fh:
        fh.write(alert.model_dump_json() + "\n")

    return {"alert_id": alert.id, "status": "ingested"}


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "dashboard.backend.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "false").lower() == "true",
        log_level=LOG_LEVEL.lower(),
    )
