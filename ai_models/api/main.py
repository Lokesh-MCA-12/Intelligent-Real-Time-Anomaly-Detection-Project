"""
main.py
=======
Lightweight FastAPI inference service for anomaly detection.
Uses scikit-learn detector and Groq API (LLaMA) for explanations.

Endpoints
---------
POST   /predict            Single-sample anomaly prediction
POST   /predict/batch      Batch anomaly prediction
GET    /health             Health check
GET    /model/info         Current model metadata
POST   /explain            Generate LLM-powered explanation via Groq
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Internal imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config import config
from ai_models.anomaly_detector.ensemble import HybridAnomalyDetector
from ai_models.api.schemas import (
    BatchPredictItem,
    BatchPredictRequest,
    BatchPredictResponse,
    ErrorResponse,
    FeatureContribution,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    ExplainRequest,
    ExplainResponse,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("anomaly_api")


# ---------------------------------------------------------------------------
# Groq Client (OpenAI-compatible)
# ---------------------------------------------------------------------------
class GroqClient:
    """Lightweight Groq API client for anomaly explanations."""

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._available = bool(api_key)

        if self._available:
            logger.info("Groq client initialized: model=%s", model)
        else:
            logger.warning("Groq API key not set - using template fallback")

    async def generate_explanation(
        self,
        anomaly_data: dict[str, Any],
        context: str = "",
    ) -> dict[str, Any]:
        """Generate explanation using Groq API."""
        if not self._available:
            return self._template_explanation(anomaly_data)

        try:
            import httpx

            prompt = self._build_prompt(anomaly_data, context)

            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": "You are an expert industrial process engineer analyzing sensor anomalies. Provide clear, actionable analysis."},
                            {"role": "user", "content": prompt},
                        ],
                        "max_tokens": 1024,
                        "temperature": 0.2,
                    },
                )
                response.raise_for_status()
                data = response.json()
                explanation = data["choices"][0]["message"]["content"]

                return {
                    "explanation": explanation,
                    "backend": "Groq-LLaMA",
                    "model": self.model,
                    "confidence": 0.85,
                }
        except Exception as e:
            logger.warning("Groq API call failed: %s - using template", e)
            return self._template_explanation(anomaly_data)

    def _build_prompt(self, anomaly_data: dict, context: str) -> str:
        """Build prompt for anomaly explanation."""
        return f"""Analyze this IoT sensor anomaly and provide a structured explanation:

Sensor ID: {anomaly_data.get('sensor_id', 'Unknown')}
Anomaly Type: {anomaly_data.get('anomaly_type', 'Unknown')}
Severity: {anomaly_data.get('severity', 'Unknown')}
Current Value: {anomaly_data.get('current_value', 'N/A')}
Threshold: {anomaly_data.get('threshold', 'N/A')}
Detection Time: {anomaly_data.get('detection_time', 'N/A')}

{f"Additional Context: {context}" if context else ""}

Provide a structured response with:
1. **What happened**: Brief description
2. **Why it happened**: Possible root causes
3. **What to do**: Recommended actions
4. **How urgent**: Urgency level (IMMEDIATE/HIGH/MEDIUM/LOW)
"""

    def _template_explanation(self, anomaly_data: dict) -> dict[str, Any]:
        """Template-based fallback explanation."""
        severity = anomaly_data.get("severity", "medium").lower()
        sensor_id = anomaly_data.get("sensor_id", "unknown")
        anomaly_type = anomaly_data.get("anomaly_type", "unknown")

        urgency_map = {
            "critical": "IMMEDIATE",
            "high": "HIGH",
            "medium": "MEDIUM",
            "low": "LOW",
        }
        urgency = urgency_map.get(severity, "MEDIUM")

        explanation = f"""**What happened**: Sensor {sensor_id} detected a {anomaly_type} anomaly.

**Why it happened**: The reading has deviated from normal operating range. This could indicate sensor malfunction, process upset, or equipment degradation.

**What to do**:
1. Verify the reading using redundant instruments
2. Check recent process changes or maintenance activities
3. Review control loop parameters for the affected sensor
4. Log findings in the shift log

**How urgent**: {urgency} — Investigate according to standard operating procedures."""

        return {
            "explanation": explanation,
            "backend": "template",
            "model": "fallback",
            "confidence": 0.5,
        }


# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
class AppState:
    """Application-wide state."""
    detector: HybridAnomalyDetector | None = None
    feature_pipeline: Any = None
    feature_names: list[str] = []
    model_version: str = "1.0.0"
    groq_client: GroqClient | None = None
    start_time: float = time.time()


app_state = AppState()


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and initialize services at startup."""
    logger.info("Starting Lightweight Anomaly Detection API...")
    app_state.start_time = time.time()

    # Initialize Groq client
    app_state.groq_client = GroqClient(
        api_key=config.groq.api_key,
        base_url=config.groq.base_url,
        model=config.groq.model,
    )

    # Try loading model from local directory
    model_dir = Path("models/hybrid_detector")
    if model_dir.exists():
        try:
            app_state.detector = HybridAnomalyDetector.load(model_dir)
            logger.info("Model loaded from %s", model_dir)
        except Exception as e:
            logger.warning("Model load failed: %s", e)

    # Load feature names
    feature_names_path = Path("models/feature_names.json")
    if feature_names_path.exists():
        app_state.feature_names = json.loads(feature_names_path.read_text())

    # Load feature pipeline
    pipeline_path = Path("models/feature_pipeline.pkl")
    if pipeline_path.exists():
        try:
            app_state.feature_pipeline = joblib.load(pipeline_path)
            logger.info("Feature pipeline loaded")
        except Exception as e:
            logger.warning("Pipeline load failed: %s", e)

    logger.info("API startup complete")
    yield
    logger.info("API shutting down")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Lightweight Anomaly Detection API",
    description="Real-time anomaly detection with Groq LLaMA explanations",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    model_loaded = app_state.detector is not None
    uptime = time.time() - app_state.start_time

    api_status = "healthy" if model_loaded else "degraded"

    return HealthResponse(
        status=api_status,
        model_loaded=model_loaded,
        model_version=app_state.model_version,
        uptime_seconds=round(uptime, 2),
        timestamp=datetime.now(timezone.utc).isoformat(),
        checks={
            "model": "ok" if model_loaded else "not_loaded",
            "pipeline": "ok" if app_state.feature_pipeline else "not_loaded",
            "groq": "ok" if app_state.groq_client and app_state.groq_client._available else "template_fallback",
        },
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest) -> PredictResponse:
    """Single-sample anomaly prediction."""
    if app_state.detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    t0 = time.perf_counter()

    try:
        reading = request.reading
        features = {}

        if reading.features:
            features = reading.features
        else:
            features = {
                "temperature": reading.temperature or 0.0,
                "pressure": reading.pressure or 0.0,
                "vibration": reading.vibration or 0.0,
                "humidity": reading.humidity or 0.0,
                "current_draw": reading.current_draw or 0.0,
                "voltage": reading.voltage or 0.0,
                "rpm": reading.rpm or 0.0,
                "flow_rate": reading.flow_rate or 0.0,
            }

        feature_names = app_state.feature_names or list(features.keys())
        row = {name: features.get(name, 0.0) for name in feature_names}
        X = np.array([[row[n] for n in feature_names]], dtype=np.float32)

        proba = app_state.detector.predict_proba(X)[0]
        threshold = request.threshold or app_state.detector.default_threshold
        is_anomaly = bool(proba >= threshold)
        confidence = float(abs(proba - 0.5) * 2.0)

        if_score = None
        lof_score = None
        try:
            if app_state.detector.isolation_forest_ is not None:
                if_score = float(app_state.detector.isolation_forest_.score_samples(X)[0])
            if app_state.detector.lof_ is not None:
                lof_score = float(app_state.detector.lof_.score_samples(X)[0])
        except Exception:
            pass

        contributions = []
        if request.explain:
            try:
                explanations = app_state.detector.explain(X, feature_names, top_k=3)
                if explanations:
                    for feat in explanations[0].get("top_features", []):
                        contributions.append(FeatureContribution(
                            feature_name=feat["feature"],
                            value=feat["value"],
                            importance=feat["importance"],
                            direction=feat.get("direction", "neutral"),
                        ))
            except Exception as e:
                logger.warning("Explanation failed: %s", e)

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return PredictResponse(
            sensor_id=reading.sensor_id,
            timestamp=reading.timestamp,
            anomaly_score=round(float(proba), 6),
            is_anomaly=is_anomaly,
            confidence=round(confidence, 6),
            threshold=threshold,
            if_score=round(if_score, 6) if if_score is not None else None,
            lof_score=round(lof_score, 6) if lof_score is not None else None,
            contributing_features=contributions,
            model_version=app_state.model_version,
            latency_ms=round(latency_ms, 3),
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {exc}",
        )


@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """Batch anomaly prediction."""
    if app_state.detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    t0 = time.perf_counter()
    feature_names = app_state.feature_names or [
        "temperature", "pressure", "vibration", "humidity",
        "current_draw", "voltage", "rpm", "flow_rate",
    ]

    try:
        rows = []
        for reading in request.readings:
            if reading.features:
                row = {name: reading.features.get(name, 0.0) for name in feature_names}
            else:
                row = {
                    "temperature": reading.temperature or 0.0,
                    "pressure": reading.pressure or 0.0,
                    "vibration": reading.vibration or 0.0,
                    "humidity": reading.humidity or 0.0,
                    "current_draw": reading.current_draw or 0.0,
                    "voltage": reading.voltage or 0.0,
                    "rpm": reading.rpm or 0.0,
                    "flow_rate": reading.flow_rate or 0.0,
                }
            rows.append([row[n] for n in feature_names])

        X_batch = np.array(rows, dtype=np.float32)

        threshold = request.threshold or app_state.detector.default_threshold
        probas = app_state.detector.predict_proba(X_batch)
        labels = (probas >= threshold).astype(int)

        predictions = []
        for i, reading in enumerate(request.readings):
            predictions.append(BatchPredictItem(
                index=i,
                sensor_id=reading.sensor_id,
                anomaly_score=round(float(probas[i]), 6),
                is_anomaly=bool(labels[i]),
                confidence=round(float(abs(probas[i] - 0.5) * 2.0), 6),
            ))

        n_anomalies = int(labels.sum())
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return BatchPredictResponse(
            predictions=predictions,
            n_anomalies=n_anomalies,
            anomaly_rate=round(float(labels.mean()), 6),
            threshold=threshold,
            model_version=app_state.model_version,
            latency_ms=round(latency_ms, 3),
        )

    except Exception as exc:
        logger.exception("Batch prediction error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference error: {exc}",
        )


@app.post("/explain", response_model=ExplainResponse)
async def explain_anomaly(request: ExplainRequest) -> ExplainResponse:
    """Generate LLM-powered explanation using Groq API."""
    if app_state.groq_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Groq client not initialized",
        )

    try:
        result = await app_state.groq_client.generate_explanation(
            anomaly_data=request.anomaly_data,
            context=request.context or "",
        )

        return ExplainResponse(
            explanation=result["explanation"],
            backend=result["backend"],
            model=result["model"],
            confidence=result["confidence"],
            anomaly_data=request.anomaly_data,
        )

    except Exception as exc:
        logger.exception("Explanation error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explanation error: {exc}",
        )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info() -> ModelInfoResponse:
    """Current model metadata."""
    if app_state.detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    detector = app_state.detector
    weights = {
        "isolation_forest": round(detector.w_isolation_forest, 4),
        "lof": round(detector.w_lof, 4),
    }

    return ModelInfoResponse(
        model_name="HybridAnomalyDetector",
        model_version=app_state.model_version,
        feature_names=app_state.feature_names,
        n_features=len(app_state.feature_names),
        ensemble_weights=weights,
        threshold=detector.default_threshold,
    )


@app.get("/alerts/recent")
async def recent_alerts(limit: int = 100):
    """Get recent alerts from alerts.jsonl on disk."""
    alerts_file = Path("data/alerts.jsonl")
    if not alerts_file.exists():
        return []
    
    alerts = []
    try:
        with open(alerts_file) as f:
            for line in f:
                if line.strip():
                    try:
                        alerts.append(json.loads(line))
                    except Exception:
                        continue
    except Exception as e:
        logger.warning("Failed to read alerts file: %s", e)
        
    try:
        alerts.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
    except Exception:
        pass
        
    return alerts[:limit]


@app.post("/retrain")
async def retrain_model():
    """Trigger model retraining and return the result report."""
    try:
        from mlops.retraining.retrain_job import retrain_model_job
        report = retrain_model_job()
        
        if report.get("status") == "success":
            model_dir = Path("models/hybrid_detector")
            app_state.detector = HybridAnomalyDetector.load(model_dir)
            
            feature_names_path = Path("models/feature_names.json")
            if feature_names_path.exists():
                app_state.feature_names = json.loads(feature_names_path.read_text())
                
            pipeline_path = Path("models/feature_pipeline.pkl")
            if pipeline_path.exists():
                app_state.feature_pipeline = joblib.load(pipeline_path)
                
            logger.info("Successfully reloaded model after retraining")
            
        return report
    except Exception as e:
        logger.exception("Failed to trigger retraining:")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retraining error: {e}",
        )


@app.get("/scheduler/jobs")
async def scheduler_jobs():
    """Get current scheduler jobs and status."""
    jobs_file = Path("data/scheduler/jobs.json")
    if not jobs_file.exists():
        return []
    try:
        with open(jobs_file) as f:
            return json.load(f)
    except Exception as e:
        logger.warning("Failed to read scheduler jobs file: %s", e)
        return []


@app.get("/")
async def root():
    """API root."""
    return {
        "service": "Lightweight Anomaly Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "ai_models.api.main:app",
        host=config.api_host,
        port=config.api_port,
        reload=True,
    )
