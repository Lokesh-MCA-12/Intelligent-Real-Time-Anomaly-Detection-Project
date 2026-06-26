"""
schemas.py
==========
Pydantic v2 request/response schemas for the Lightweight Anomaly Detection API.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class FeatureContribution(BaseModel):
    """Single feature's contribution to anomaly score."""
    feature_name: str = Field(..., description="Feature column name")
    value: float = Field(..., description="Observed feature value")
    importance: float = Field(..., ge=0.0, le=1.0, description="Importance in [0, 1]")
    direction: str = Field(default="neutral", pattern=r"^(high|low|neutral)$")


class SensorReading(BaseModel):
    """A single IoT sensor reading."""
    sensor_id: str | None = Field(None, description="Sensor identifier")
    timestamp: str | None = Field(None, description="ISO-8601 timestamp")
    temperature: float | None = Field(None, description="Temperature (°C)")
    pressure: float | None = Field(None, description="Pressure (Pa)")
    vibration: float | None = Field(None, description="Vibration (m/s²)")
    humidity: float | None = Field(None, description="Relative humidity (%)")
    current_draw: float | None = Field(None, description="Current draw (A)")
    voltage: float | None = Field(None, description="Voltage (V)")
    rpm: float | None = Field(None, description="Rotations per minute")
    flow_rate: float | None = Field(None, description="Flow rate (L/min)")
    features: dict[str, float] = Field(
        default_factory=dict,
        description="Pre-computed feature vector",
    )

    model_config = {"extra": "allow"}

    @model_validator(mode="after")
    def check_at_least_one_field(self) -> "SensorReading":
        raw_fields = [
            self.temperature, self.pressure, self.vibration,
            self.humidity, self.current_draw, self.voltage,
            self.rpm, self.flow_rate,
        ]
        has_raw = any(v is not None for v in raw_fields)
        has_features = bool(self.features)
        if not has_raw and not has_features:
            raise ValueError("At least one measurement or features dict required.")
        return self


class PredictRequest(BaseModel):
    """Request for single-sample prediction."""
    reading: SensorReading = Field(..., description="Sensor reading to score")
    explain: bool = Field(True, description="Return feature contributions")
    threshold: float | None = Field(None, ge=0.0, le=1.0)


class BatchPredictRequest(BaseModel):
    """Request for batch prediction."""
    readings: list[SensorReading] = Field(
        ..., min_length=1, max_length=1000,
        description="List of sensor readings (max 1000)",
    )
    explain: bool = Field(False)
    threshold: float | None = Field(None, ge=0.0, le=1.0)


class ExplainRequest(BaseModel):
    """Request for LLM-powered explanation."""
    anomaly_data: dict[str, Any] = Field(
        ...,
        description="Anomaly event data including sensor_id, anomaly_type, severity, etc.",
    )
    context: str | None = Field(None, description="Additional context")


class PredictResponse(BaseModel):
    """Response from single-sample prediction."""
    sensor_id: str | None = Field(None)
    timestamp: str | None = Field(None)
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    is_anomaly: bool = Field(...)
    confidence: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(...)
    if_score: float | None = Field(None, description="Isolation Forest score")
    lof_score: float | None = Field(None, description="Local Outlier Factor score")
    contributing_features: list[FeatureContribution] = Field(default_factory=list)
    model_version: str = Field(...)
    latency_ms: float = Field(..., ge=0.0)


class BatchPredictItem(BaseModel):
    """Single prediction result in batch response."""
    index: int = Field(...)
    sensor_id: str | None = Field(None)
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    is_anomaly: bool = Field(...)
    confidence: float = Field(..., ge=0.0, le=1.0)
    if_score: float | None = Field(None)
    lof_score: float | None = Field(None)
    contributing_features: list[FeatureContribution] = Field(default_factory=list)


class BatchPredictResponse(BaseModel):
    """Response from batch prediction."""
    predictions: list[BatchPredictItem] = Field(...)
    n_anomalies: int = Field(..., ge=0)
    anomaly_rate: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(...)
    model_version: str = Field(...)
    latency_ms: float = Field(..., ge=0.0)


class ExplainResponse(BaseModel):
    """Response from LLM explanation."""
    explanation: str = Field(...)
    backend: str = Field(..., description="LLM backend used (xAI-Grok or template)")
    model: str = Field(...)
    confidence: float = Field(..., ge=0.0, le=1.0)
    anomaly_data: dict[str, Any] = Field(...)


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., pattern=r"^(healthy|degraded|unhealthy)$")
    model_loaded: bool = Field(...)
    model_version: str = Field(...)
    uptime_seconds: float = Field(..., ge=0.0)
    timestamp: str = Field(...)
    checks: dict[str, Any] = Field(default_factory=dict)


class ModelInfoResponse(BaseModel):
    """Model metadata response."""
    model_name: str = Field(...)
    model_version: str = Field(...)
    feature_names: list[str] = Field(default_factory=list)
    n_features: int = Field(..., ge=0)
    ensemble_weights: dict[str, float] = Field(default_factory=dict)
    threshold: float = Field(...)


class ErrorResponse(BaseModel):
    """Structured error response."""
    error: str = Field(...)
    message: str = Field(...)
    detail: Any | None = Field(None)
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
