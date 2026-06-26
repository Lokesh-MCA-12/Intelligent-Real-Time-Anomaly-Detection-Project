"""
feature_repo.py
===============
Feast Feature Repository for the Intelligent Real-Time Anomaly Detection platform.

This module defines all feature views, entities, and on-demand feature views
used by the anomaly detection models. Features are grouped into three domains:
  - IoT Sensor Statistics
  - Application Log Statistics
  - User Session Statistics

Usage:
    feast apply          # Apply all feature definitions to the registry
    feast materialize    # Push historical features to the online store
"""

from datetime import timedelta

import pandas as pd
from feast import (
    Entity,
    FeatureStore,
    FeatureView,
    Field,
    FileSource,
    PushSource,
    RequestSource,
)
from feast.on_demand_feature_view import on_demand_feature_view
from feast.types import Float32, Float64, Int64, String, UnixTimestamp

# ---------------------------------------------------------------------------
# Data Sources
# ---------------------------------------------------------------------------

iot_sensor_source = FileSource(
    name="iot_sensor_source",
    path="data/feast/iot_sensor_stats.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="Historical IoT sensor statistics stored as Parquet",
)

app_log_source = FileSource(
    name="app_log_source",
    path="data/feast/app_log_stats.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="Historical application log statistics stored as Parquet",
)

user_session_source = FileSource(
    name="user_session_source",
    path="data/feast/user_session_stats.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="Historical user session statistics stored as Parquet",
)

# Push source for real-time feature ingestion (streaming)
iot_push_source = PushSource(
    name="iot_push_source",
    batch_source=iot_sensor_source,
)

# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------

sensor_entity = Entity(
    name="sensor_id",
    value_type=String,
    join_keys=["sensor_id"],
    description=(
        "Unique identifier for an IoT sensor device. "
        "Used to join sensor-level features across feature views."
    ),
)

user_entity = Entity(
    name="user_id",
    value_type=String,
    join_keys=["user_id"],
    description=(
        "Unique identifier for a platform user. "
        "Used to join user-session features across feature views."
    ),
)

service_entity = Entity(
    name="service_id",
    value_type=String,
    join_keys=["service_id"],
    description=(
        "Unique identifier for a monitored microservice. "
        "Used to join application-log features."
    ),
)

# ---------------------------------------------------------------------------
# Feature Views
# ---------------------------------------------------------------------------

iot_sensor_stats = FeatureView(
    name="iot_sensor_stats",
    entities=[sensor_entity],
    ttl=timedelta(hours=24),
    schema=[
        # Rolling 1-minute statistics
        Field(name="rolling_mean_temp_1m",     dtype=Float32, description="1-min rolling mean temperature (°C)"),
        Field(name="rolling_std_temp_1m",      dtype=Float32, description="1-min rolling std temperature (°C)"),
        Field(name="rolling_min_temp_1m",      dtype=Float32, description="1-min rolling min temperature (°C)"),
        Field(name="rolling_max_temp_1m",      dtype=Float32, description="1-min rolling max temperature (°C)"),
        # Rolling 5-minute statistics
        Field(name="rolling_mean_temp_5m",     dtype=Float32, description="5-min rolling mean temperature (°C)"),
        Field(name="rolling_std_temp_5m",      dtype=Float32, description="5-min rolling std temperature (°C)"),
        Field(name="rolling_mean_pressure_5m", dtype=Float32, description="5-min rolling mean pressure (Pa)"),
        Field(name="rolling_std_pressure_5m",  dtype=Float32, description="5-min rolling std pressure (Pa)"),
        # Rolling 15-minute statistics
        Field(name="rolling_mean_temp_15m",    dtype=Float32, description="15-min rolling mean temperature (°C)"),
        Field(name="rolling_std_temp_15m",     dtype=Float32, description="15-min rolling std temperature (°C)"),
        Field(name="rolling_mean_pressure_15m",dtype=Float32, description="15-min rolling mean pressure (Pa)"),
        # Rate of change features
        Field(name="rate_of_change_temp",      dtype=Float32, description="First-order derivative of temperature over 1 reading"),
        Field(name="rate_of_change_pressure",  dtype=Float32, description="First-order derivative of pressure over 1 reading"),
        # Lag features
        Field(name="temp_lag_1",               dtype=Float32, description="Temperature at t-1 reading"),
        Field(name="temp_lag_5",               dtype=Float32, description="Temperature at t-5 readings"),
        Field(name="temp_lag_15",              dtype=Float32, description="Temperature at t-15 readings"),
        Field(name="pressure_lag_1",           dtype=Float32, description="Pressure at t-1 reading"),
        # Z-score features
        Field(name="temp_zscore",              dtype=Float32, description="Z-score normalized temperature"),
        Field(name="pressure_zscore",          dtype=Float32, description="Z-score normalized pressure"),
        # Raw readings
        Field(name="temperature",              dtype=Float32, description="Raw temperature reading (°C)"),
        Field(name="pressure",                 dtype=Float32, description="Raw pressure reading (Pa)"),
        Field(name="vibration",                dtype=Float32, description="Raw vibration reading (m/s²)"),
        Field(name="humidity",                 dtype=Float32, description="Raw humidity reading (%)"),
        Field(name="current_draw",             dtype=Float32, description="Current draw (A)"),
        Field(name="voltage",                  dtype=Float32, description="Voltage reading (V)"),
        Field(name="rpm",                      dtype=Float32, description="Rotations per minute"),
        Field(name="flow_rate",                dtype=Float32, description="Fluid flow rate (L/min)"),
    ],
    online=True,
    source=iot_sensor_source,
    tags={
        "domain": "iot",
        "version": "v1",
        "team": "platform-ml",
    },
    description="Rolling statistics and lag features for IoT sensor readings",
)

app_log_stats = FeatureView(
    name="app_log_stats",
    entities=[service_entity],
    ttl=timedelta(hours=6),
    schema=[
        # Error and warning rates
        Field(name="error_rate_1min",        dtype=Float32, description="Error log rate per minute (errors/min)"),
        Field(name="error_rate_5min",        dtype=Float32, description="Error log rate per 5 minutes"),
        Field(name="warn_rate_1min",         dtype=Float32, description="Warning log rate per minute"),
        Field(name="warn_rate_5min",         dtype=Float32, description="Warning log rate per 5 minutes"),
        # Latency percentiles
        Field(name="latency_p50",            dtype=Float32, description="50th-percentile request latency (ms)"),
        Field(name="latency_p95",            dtype=Float32, description="95th-percentile request latency (ms)"),
        Field(name="latency_p99",            dtype=Float32, description="99th-percentile request latency (ms)"),
        Field(name="latency_mean",           dtype=Float32, description="Mean request latency (ms)"),
        # Request throughput
        Field(name="request_count_1min",     dtype=Int64,   description="Request count over last 1 minute"),
        Field(name="request_count_5min",     dtype=Int64,   description="Request count over last 5 minutes"),
        Field(name="error_count_1min",       dtype=Int64,   description="Error count over last 1 minute"),
        # Rolling change
        Field(name="latency_p95_rate_change",dtype=Float32, description="Rate of change of p95 latency"),
        Field(name="error_rate_zscore",      dtype=Float32, description="Z-score of error rate vs baseline"),
    ],
    online=True,
    source=app_log_source,
    tags={
        "domain": "application",
        "version": "v1",
        "team": "platform-ml",
    },
    description="Aggregated application log metrics for anomaly detection",
)

user_session_stats = FeatureView(
    name="user_session_stats",
    entities=[user_entity],
    ttl=timedelta(hours=2),
    schema=[
        # Session-level features
        Field(name="session_duration_secs",  dtype=Float32, description="Duration of current session (seconds)"),
        Field(name="page_views",             dtype=Int64,   description="Total page views in current session"),
        Field(name="click_rate",             dtype=Float32, description="Click events per second in session"),
        Field(name="purchase_probability",   dtype=Float32, description="ML-estimated purchase probability [0,1]"),
        # Historical aggregates
        Field(name="avg_session_duration_7d",dtype=Float32, description="Mean session duration over last 7 days"),
        Field(name="sessions_last_24h",      dtype=Int64,   description="Number of sessions in last 24 hours"),
        Field(name="failed_logins_1h",       dtype=Int64,   description="Failed login attempts in last 1 hour"),
        Field(name="unique_ips_24h",         dtype=Int64,   description="Unique source IPs in last 24 hours"),
        # Derived behavioural signals
        Field(name="click_rate_zscore",      dtype=Float32, description="Z-score of click rate vs user baseline"),
        Field(name="session_duration_zscore",dtype=Float32, description="Z-score of session duration vs user baseline"),
        Field(name="geo_anomaly_flag",       dtype=Float32, description="Soft flag [0,1] for geographic anomaly"),
    ],
    online=True,
    source=user_session_source,
    tags={
        "domain": "user",
        "version": "v1",
        "team": "platform-ml",
    },
    description="User session statistics and behavioural features",
)

# ---------------------------------------------------------------------------
# Request Source for On-Demand Feature Views
# ---------------------------------------------------------------------------

# On-demand features require a RequestSource that defines the input schema
# for features passed at inference time (not stored in the feature store).
odfv_request_source = RequestSource(
    name="odfv_request_source",
    schema=[
        Field(name="temperature",    dtype=Float32),
        Field(name="pressure",       dtype=Float32),
        Field(name="vibration",      dtype=Float32),
        Field(name="current_draw",   dtype=Float32),
        Field(name="voltage",        dtype=Float32),
        Field(name="rpm",            dtype=Float32),
        Field(name="flow_rate",      dtype=Float32),
        Field(name="rolling_mean_temp_5m",     dtype=Float32),
        Field(name="rolling_std_temp_5m",      dtype=Float32),
        Field(name="rolling_mean_pressure_5m", dtype=Float32),
        Field(name="latency_p95",    dtype=Float32),
        Field(name="error_rate_1min",dtype=Float32),
    ],
)

# ---------------------------------------------------------------------------
# On-Demand Feature Views (composite / derived features)
# ---------------------------------------------------------------------------


@on_demand_feature_view(
    sources=[odfv_request_source],
    schema=[
        Field(name="power_consumption",      dtype=Float64),
        Field(name="temp_pressure_ratio",    dtype=Float64),
        Field(name="vibration_rpm_ratio",    dtype=Float64),
        Field(name="temp_deviation_from_mean",dtype=Float64),
        Field(name="pressure_deviation_from_mean", dtype=Float64),
        Field(name="system_stress_index",    dtype=Float64),
        Field(name="combined_anomaly_signal",dtype=Float64),
    ],
    description=(
        "Composite on-demand features derived from raw sensor readings "
        "and rolling statistics. Computed at inference time."
    ),
)
def composite_sensor_features(inputs: pd.DataFrame) -> pd.DataFrame:
    """
    Compute composite sensor features at inference time.

    This on-demand feature view derives cross-feature signals that are
    more informative for anomaly detection than individual readings.

    Parameters
    ----------
    inputs : pd.DataFrame
        DataFrame containing columns matching the ``odfv_request_source``
        schema (temperature, pressure, vibration, current_draw, voltage,
        rpm, flow_rate, rolling stats, latency_p95, error_rate_1min).

    Returns
    -------
    pd.DataFrame
        DataFrame with composite feature columns.
    """
    df = pd.DataFrame()

    # Power consumption: P = V × I
    df["power_consumption"] = inputs["voltage"] * inputs["current_draw"]

    # Temperature-to-pressure ratio (physics-based feature)
    df["temp_pressure_ratio"] = inputs["temperature"] / (
        inputs["pressure"].replace(0, float("nan")) + 1e-9
    )

    # Vibration per RPM (mechanical wear signal)
    df["vibration_rpm_ratio"] = inputs["vibration"] / (
        inputs["rpm"].replace(0, float("nan")) + 1e-9
    )

    # Deviation of current temp from rolling mean
    df["temp_deviation_from_mean"] = (
        inputs["temperature"] - inputs["rolling_mean_temp_5m"]
    ).abs()

    # Deviation of current pressure from rolling mean
    df["pressure_deviation_from_mean"] = (
        inputs["pressure"] - inputs["rolling_mean_pressure_5m"]
    ).abs()

    # System stress index: normalised composite pressure signal
    df["system_stress_index"] = (
        df["temp_deviation_from_mean"] / (inputs["rolling_std_temp_5m"] + 1e-9)
    ).clip(0, 10)

    # Combined anomaly signal (sensor + application layer)
    # Blends mechanical stress with application-layer signals
    latency_signal = (inputs["latency_p95"] / 1000.0).clip(0, 5)  # normalise ms→s
    error_signal = inputs["error_rate_1min"].clip(0, 10) / 10.0
    df["combined_anomaly_signal"] = (
        0.5 * df["system_stress_index"] / 10.0
        + 0.3 * latency_signal / 5.0
        + 0.2 * error_signal
    )

    return df


# ---------------------------------------------------------------------------
# Registry export  (feast apply picks up all top-level objects)
# ---------------------------------------------------------------------------

__all__ = [
    # Data sources
    "iot_sensor_source",
    "app_log_source",
    "user_session_source",
    "iot_push_source",
    # Entities
    "sensor_entity",
    "user_entity",
    "service_entity",
    # Feature views
    "iot_sensor_stats",
    "app_log_stats",
    "user_session_stats",
    # On-demand
    "odfv_request_source",
    "composite_sensor_features",
]
