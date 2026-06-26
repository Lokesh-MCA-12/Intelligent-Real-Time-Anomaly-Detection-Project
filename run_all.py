"""
run_all.py
==========
Complete end-to-end runner for the Lightweight Anomaly Detection Platform.
Trains the model on synthetic data, starts the simulator, API server, and dashboard.

Usage:
    python run_all.py              # Run everything
    python run_all.py --train-only # Just train the model
    python run_all.py --no-sim     # Skip simulator
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_all")

# Graceful shutdown
_shutdown = threading.Event()


def _handle_signal(signum, frame):
    logger.info("Shutdown signal received")
    _shutdown.set()


# =========================================================================
# STEP 1: Generate synthetic training data
# =========================================================================
def generate_training_data(n_samples: int = 5000, n_features: int = 8) -> tuple:
    """Generate synthetic IoT sensor data for training."""
    import numpy as np
    import pandas as pd
    from config import DATA_DIR

    logger.info("Generating %d synthetic training samples...", n_samples)

    rng = np.random.default_rng(42)
    sensor_columns = [
        "temperature", "pressure", "vibration", "humidity",
        "current_draw", "voltage", "rpm", "flow_rate",
    ]

    # Normal data
    n_normal = int(n_samples * 0.95)
    n_anomaly = n_samples - n_normal

    X_normal = np.column_stack([
        rng.normal(65, 2.5, n_normal),    # temperature
        rng.normal(4.5, 0.3, n_normal),   # pressure
        rng.normal(12, 1.8, n_normal),    # vibration
        rng.normal(55, 5, n_normal),      # humidity
        rng.normal(10, 1.5, n_normal),    # current_draw
        rng.normal(220, 5, n_normal),     # voltage
        rng.normal(1500, 50, n_normal),   # rpm
        rng.normal(8, 1.0, n_normal),     # flow_rate
    ]).astype(np.float32)

    X_anomaly = np.column_stack([
        rng.normal(90, 8, n_anomaly),     # temperature spike
        rng.normal(7, 1.5, n_anomaly),    # pressure high
        rng.normal(30, 5, n_anomaly),     # vibration high
        rng.normal(55, 5, n_anomaly),     # humidity normal
        rng.normal(10, 1.5, n_anomaly),   # current_draw normal
        rng.normal(220, 5, n_anomaly),    # voltage normal
        rng.normal(1500, 50, n_anomaly),  # rpm normal
        rng.normal(8, 1.0, n_anomaly),    # flow_rate normal
    ]).astype(np.float32)

    X = np.vstack([X_normal, X_anomaly])
    y = np.array([0] * n_normal + [1] * n_anomaly)

    # Save as CSV
    df = pd.DataFrame(X, columns=sensor_columns)
    df["label"] = y
    df["timestamp"] = pd.date_range("2024-01-01", periods=len(df), freq="1s")

    data_dir = DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "training_data.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Training data saved to %s (%d samples)", csv_path, len(df))

    return X_normal, X, y, sensor_columns


# =========================================================================
# STEP 2: Train the anomaly detector
# =========================================================================
def train_model():
    """Train the lightweight anomaly detector."""
    from config import MODELS_DIR

    logger.info("=" * 60)
    logger.info("  STEP 1: Training Anomaly Detector")
    logger.info("=" * 60)

    X_normal, X_all, y_all, feature_names = generate_training_data()

    from ai_models.anomaly_detector.ensemble import HybridAnomalyDetector

    detector = HybridAnomalyDetector(
        w_isolation_forest=0.6,
        w_lof=0.4,
        default_threshold=0.5,
    )

    logger.info("Training on %d normal samples...", len(X_normal))
    detector.fit(X_normal, feature_names=feature_names, verbose=True)

    # Evaluate
    proba = detector.predict_proba(X_all)
    labels = detector.predict(X_all)

    from sklearn.metrics import f1_score, precision_score, recall_score

    f1 = f1_score(y_all, labels)
    precision = precision_score(y_all, labels)
    recall = recall_score(y_all, labels)

    logger.info("Training metrics:")
    logger.info("  F1:       %.4f", f1)
    logger.info("  Precision: %.4f", precision)
    logger.info("  Recall:    %.4f", recall)
    logger.info("  Anomaly rate: %.2f%%", labels.mean() * 100)

    # Save model
    model_dir = MODELS_DIR / "hybrid_detector"
    detector.save(model_dir)

    # Save feature names
    feat_names_path = MODELS_DIR / "feature_names.json"
    with open(feat_names_path, "w") as f:
        json.dump(feature_names, f)

    logger.info("Model saved to %s", model_dir)
    return detector


# =========================================================================
# STEP 3: Start the data simulator
# =========================================================================
def start_simulator():
    """Start the lightweight data simulator."""
    logger.info("Starting data simulator...")

    from data_pipeline.streaming.lightweight_stream import get_stream
    from data_pipeline.kafka.producer.lightweight_simulator import IoTSensorSimulator
    from data_pipeline.kafka.producer.lightweight_simulator import _shutdown_event as sim_shutdown

    stream = get_stream()
    from data_pipeline.streaming.lightweight_stream import StreamProducer
    producer = StreamProducer(stream)

    simulator = IoTSensorSimulator(producer=producer)

    thread = threading.Thread(target=simulator.run, name="simulator", daemon=True)
    thread.start()

    logger.info("Data simulator started (producing to in-memory stream)")
    return thread


# =========================================================================
# STEP 4: Start the API server
# =========================================================================
def start_api_server():
    """Start the FastAPI server."""
    from config import config

    logger.info("Starting API server on port %d...", config.api_port)

    import uvicorn
    uvicorn.run(
        "ai_models.api.main:app",
        host=config.api_host,
        port=config.api_port,
        log_level="info",
    )


# =========================================================================
# STEP 5: Quick API test
# =========================================================================
def test_api():
    """Quick test of the API endpoints."""
    import httpx

    base_url = f"http://localhost:{os.getenv('API_PORT', 8000)}"

    logger.info("Testing API at %s...", base_url)

    try:
        # Health check
        resp = httpx.get(f"{base_url}/health", timeout=5.0)
        if resp.status_code == 200:
            logger.info("  ✅ Health check: %s", resp.json()["status"])
        else:
            logger.warning("  ⚠️ Health check returned %d", resp.status_code)

        # Model info
        resp = httpx.get(f"{base_url}/model/info", timeout=5.0)
        if resp.status_code == 200:
            info = resp.json()
            logger.info("  ✅ Model info: %s (%d features)", info["model_name"], info["n_features"])
        else:
            logger.warning("  ⚠️ Model info returned %d", resp.status_code)

        # Single prediction
        payload = {
            "reading": {
                "sensor_id": "sensor_00",
                "temperature": 85.3,
                "pressure": 4.8,
                "vibration": 25.0,
                "humidity": 55.0,
                "current_draw": 12.0,
                "voltage": 218.0,
                "rpm": 1520.0,
                "flow_rate": 8.2,
            },
            "explain": True,
        }
        resp = httpx.post(f"{base_url}/predict", json=payload, timeout=5.0)
        if resp.status_code == 200:
            result = resp.json()
            logger.info(
                "  ✅ Prediction: score=%.4f, anomaly=%s, confidence=%.4f",
                result["anomaly_score"],
                result["is_anomaly"],
                result["confidence"],
            )
        else:
            logger.warning("  ⚠️ Prediction returned %d: %s", resp.status_code, resp.text[:200])

        # LLM explanation
        explain_payload = {
            "anomaly_data": {
                "sensor_id": "sensor_00",
                "anomaly_type": "spike",
                "severity": "high",
                "current_value": "85.3°C",
                "threshold": "70°C",
                "detection_time": "2024-01-15T10:30:00Z",
            }
        }
        resp = httpx.post(f"{base_url}/explain", json=explain_payload, timeout=30.0)
        if resp.status_code == 200:
            result = resp.json()
            logger.info("  ✅ Explanation: backend=%s, confidence=%.2f", result["backend"], result["confidence"])
            logger.info("  Explanation preview: %s...", result["explanation"][:150])
        else:
            logger.warning("  ⚠️ Explanation returned %d: %s", resp.status_code, resp.text[:200])

    except httpx.ConnectError:
        logger.warning("  ⚠️ API not reachable (server may still be starting)")
    except Exception as e:
        logger.warning("  ⚠️ API test failed: %s", e)


# =========================================================================
# Main
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="Run the complete Lightweight Anomaly Detection Platform")
    parser.add_argument("--train-only", action="store_true", help="Only train the model")
    parser.add_argument("--no-sim", action="store_true", help="Skip the data simulator")
    parser.add_argument("--no-test", action="store_true", help="Skip API testing")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    print()
    print("=" * 70)
    print("  🚀 Lightweight Anomaly Detection Platform")
    print("  Powered by scikit-learn + Groq LLaMA")
    print("=" * 70)
    print()

    # Step 1: Train model
    train_model()

    if args.train_only:
        logger.info("Training complete. Exiting (--train-only mode).")
        return

    print()
    print("=" * 70)
    print("  STEP 2: Starting Services")
    print("=" * 70)
    print()

    # Step 2: Start simulator
    sim_thread = None
    if not args.no_sim:
        sim_thread = start_simulator()
        time.sleep(2)

    # Step 3: Start API server in background
    api_thread = threading.Thread(
        target=start_api_server,
        name="api-server",
        daemon=True,
    )
    api_thread.start()

    # Wait for API to start
    logger.info("Waiting for API server to start...")
    time.sleep(5)

    # Step 4: Test API
    if not args.no_test:
        test_api()

    print()
    print("=" * 70)
    print("  ✅ Platform is running!")
    print()
    print("  API Server:  http://localhost:8000")
    print("  API Docs:    http://localhost:8000/docs")
    print("  Health:      http://localhost:8000/health")
    print()
    print("  To start the dashboard:")
    print("    streamlit run dashboard/streamlit_app.py")
    print()
    print("  Press Ctrl+C to stop")
    print("=" * 70)
    print()

    # Keep running
    try:
        while not _shutdown.is_set():
            _shutdown.wait(timeout=1.0)
    except KeyboardInterrupt:
        pass

    logger.info("Shutting down...")


if __name__ == "__main__":
    main()
