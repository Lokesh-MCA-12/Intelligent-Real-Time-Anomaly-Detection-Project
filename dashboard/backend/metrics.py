"""
dashboard/backend/metrics.py
=============================
Prometheus metrics definitions for the Intelligent Real-Time Anomaly
Detection platform.

All metrics are registered in the default Prometheus registry so they are
automatically included in the ``/metrics`` endpoint served by FastAPI.

Usage
-----
Import the metric objects in other modules and call ``.inc()``, ``.set()``,
or ``.observe()`` on them as appropriate.

    from dashboard.backend.metrics import ANOMALY_DETECTION_TOTAL
    ANOMALY_DETECTION_TOTAL.labels(severity="high", sensor="S01", anomaly_type="spike").inc()
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Info

# ---------------------------------------------------------------------------
# Namespace / subsystem conventions
# ---------------------------------------------------------------------------
NAMESPACE = "anomaly_detection"

# ---------------------------------------------------------------------------
# 1. anomaly_detection_total
#    Counter incremented for every anomaly alert produced by the pipeline.
# ---------------------------------------------------------------------------
ANOMALY_DETECTION_TOTAL = Counter(
    name=f"{NAMESPACE}_total",
    documentation=(
        "Total number of anomaly detection events, partitioned by severity, "
        "sensor identifier, and anomaly type."
    ),
    labelnames=["severity", "sensor", "anomaly_type"],
)

# ---------------------------------------------------------------------------
# 2. anomaly_score_histogram
#    Distribution of anomaly scores across all sensors.
# ---------------------------------------------------------------------------
ANOMALY_SCORE_HISTOGRAM = Histogram(
    name=f"{NAMESPACE}_score",
    documentation=(
        "Histogram of raw anomaly scores (0.0 – 1.0) produced by the model, "
        "broken down by sensor."
    ),
    labelnames=["sensor"],
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

# ---------------------------------------------------------------------------
# 3. pipeline_events_per_second
#    Gauge reflecting the current throughput of the Kafka → Flink pipeline.
# ---------------------------------------------------------------------------
PIPELINE_EVENTS_PER_SECOND = Gauge(
    name=f"{NAMESPACE}_pipeline_events_per_second",
    documentation=(
        "Current rate of events flowing through the streaming pipeline "
        "(events/second), as reported by the Flink job metrics."
    ),
)

# ---------------------------------------------------------------------------
# 4. model_drift_score
#    Gauge holding the most recent aggregate drift score from Evidently AI.
# ---------------------------------------------------------------------------
MODEL_DRIFT_SCORE = Gauge(
    name=f"{NAMESPACE}_model_drift_score",
    documentation=(
        "Latest aggregate drift score (0.0 – 1.0) from the Evidently AI "
        "drift monitor. Values above 0.3 indicate significant drift."
    ),
)

# ---------------------------------------------------------------------------
# 5. kafka_consumer_lag
#    Gauge for Kafka consumer group lag, per topic.
# ---------------------------------------------------------------------------
KAFKA_CONSUMER_LAG = Gauge(
    name=f"{NAMESPACE}_kafka_consumer_lag",
    documentation=(
        "Number of messages the consumer group is lagging behind the "
        "head of the partition, broken down by Kafka topic."
    ),
    labelnames=["topic"],
)

# ---------------------------------------------------------------------------
# 6. llm_explanation_latency_seconds
#    Histogram of LLM explanation generation latency.
# ---------------------------------------------------------------------------
LLM_EXPLANATION_LATENCY = Histogram(
    name=f"{NAMESPACE}_llm_explanation_latency_seconds",
    documentation=(
        "End-to-end latency in seconds for generating an LLM-based natural "
        "language explanation for a detected anomaly."
    ),
    labelnames=["model_provider"],
    buckets=(0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0),
)

# ---------------------------------------------------------------------------
# 7. retraining_triggered_total
#    Counter incremented every time the RetrainingTrigger fires a retrain job.
# ---------------------------------------------------------------------------
RETRAINING_TRIGGERED_TOTAL = Counter(
    name=f"{NAMESPACE}_retraining_triggered_total",
    documentation=(
        "Total number of model retraining jobs triggered, partitioned by "
        "the root cause that caused the trigger."
    ),
    labelnames=["trigger_reason"],
)

# ---------------------------------------------------------------------------
# 8. model_f1_score (Gauge — updated after each retraining)
# ---------------------------------------------------------------------------
MODEL_F1_SCORE = Gauge(
    name=f"{NAMESPACE}_model_f1_score",
    documentation=(
        "F1 score of the current Production champion model, updated after "
        "each successful retraining cycle."
    ),
    labelnames=["model_version"],
)

# ---------------------------------------------------------------------------
# 9. data_quality_score (Gauge — data completeness/consistency score)
# ---------------------------------------------------------------------------
DATA_QUALITY_SCORE = Gauge(
    name=f"{NAMESPACE}_data_quality_score",
    documentation=(
        "Composite data quality score (0.0 – 1.0) reflecting the completeness "
        "and consistency of ingested sensor readings."
    ),
    labelnames=["source"],
)

# ---------------------------------------------------------------------------
# 10. flink_job_uptime_seconds (Gauge)
# ---------------------------------------------------------------------------
FLINK_JOB_UPTIME_SECONDS = Gauge(
    name=f"{NAMESPACE}_flink_job_uptime_seconds",
    documentation="Uptime in seconds of a named Flink streaming job.",
    labelnames=["job_name"],
)

# ---------------------------------------------------------------------------
# 11. api_request_latency_seconds (Histogram — FastAPI endpoint latency)
# ---------------------------------------------------------------------------
API_REQUEST_LATENCY = Histogram(
    name=f"{NAMESPACE}_api_request_latency_seconds",
    documentation="Latency of FastAPI dashboard backend requests, by endpoint.",
    labelnames=["method", "endpoint", "status_code"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

# ---------------------------------------------------------------------------
# 12. model_info — static metadata label set
# ---------------------------------------------------------------------------
MODEL_INFO = Info(
    name=f"{NAMESPACE}_model",
    documentation="Static metadata about the currently deployed anomaly detection model.",
)

# ---------------------------------------------------------------------------
# Convenience: set default label values on startup
# ---------------------------------------------------------------------------
def initialise_default_labels() -> None:
    """
    Pre-initialise metric label combinations with zero values so that Grafana
    dashboards display immediately even before real events arrive.

    Call this once at application startup.
    """
    default_severities = ["low", "medium", "high", "critical"]
    default_sensors = ["sensor_001", "sensor_002", "sensor_003"]
    default_anomaly_types = ["spike", "drift", "flatline", "oscillation", "missing"]
    default_topics = ["sensor-readings", "anomaly-events", "model-predictions"]

    for severity in default_severities:
        for sensor in default_sensors:
            for anomaly_type in default_anomaly_types:
                ANOMALY_DETECTION_TOTAL.labels(
                    severity=severity, sensor=sensor, anomaly_type=anomaly_type
                )

    for sensor in default_sensors:
        ANOMALY_SCORE_HISTOGRAM.labels(sensor=sensor)

    for topic in default_topics:
        KAFKA_CONSUMER_LAG.labels(topic=topic)

    for provider in ["openai", "anthropic", "ollama", "local"]:
        LLM_EXPLANATION_LATENCY.labels(model_provider=provider)

    for reason in ["drift_score", "accuracy_drop", "age_exceeded", "manual", "scheduled"]:
        RETRAINING_TRIGGERED_TOTAL.labels(trigger_reason=reason)

    for source in ["kafka", "delta_lake", "csv"]:
        DATA_QUALITY_SCORE.labels(source=source)

    # Set sensible initial values
    PIPELINE_EVENTS_PER_SECOND.set(0.0)
    MODEL_DRIFT_SCORE.set(0.0)
    DATA_QUALITY_SCORE.labels(source="kafka").set(1.0)

    MODEL_INFO.info(
        {
            "name": "anomaly_detector",
            "version": "unknown",
            "framework": "scikit-learn",
            "algorithm": "RandomForest",
        }
    )
