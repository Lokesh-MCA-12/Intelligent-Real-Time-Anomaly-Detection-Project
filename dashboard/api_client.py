"""
api_client.py
=============
Lightweight API client for the Streamlit dashboard.
Handles communication with the FastAPI backend.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

import os
DEFAULT_API_URL = f"http://localhost:{os.getenv('API_PORT', '8002')}"


class APIClient:
    """Client for communicating with the Anomaly Detection API."""

    def __init__(self, base_url: str = DEFAULT_API_URL, timeout: float = 10.0):
        self.base_url = base_url
        self.timeout = timeout

    def health(self) -> dict[str, Any] | None:
        """Check API health."""
        try:
            resp = httpx.get(f"{self.base_url}/health", timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Health check failed: %s", e)
            return None

    def model_info(self) -> dict[str, Any] | None:
        """Get model metadata."""
        try:
            resp = httpx.get(f"{self.base_url}/model/info", timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Model info failed: %s", e)
            return None

    def predict(self, reading: dict[str, Any], explain: bool = True) -> dict[str, Any] | None:
        """Send single prediction request."""
        try:
            payload = {"reading": reading, "explain": explain}
            resp = httpx.post(
                f"{self.base_url}/predict",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Prediction failed: %s", e)
            return None

    def predict_batch(self, readings: list[dict], threshold: float | None = None) -> dict[str, Any] | None:
        """Send batch prediction request."""
        try:
            payload = {"readings": readings, "explain": False}
            if threshold is not None:
                payload["threshold"] = threshold
            resp = httpx.post(
                f"{self.base_url}/predict/batch",
                json=payload,
                timeout=30.0,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Batch prediction failed: %s", e)
            return None

    def explain(self, anomaly_data: dict[str, Any], context: str = "") -> dict[str, Any] | None:
        """Request LLM explanation from Groq API."""
        try:
            payload = {"anomaly_data": anomaly_data, "context": context}
            resp = httpx.post(
                f"{self.base_url}/explain",
                json=payload,
                timeout=30.0,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Explanation failed: %s", e)
            return None

    def is_reachable(self) -> bool:
        """Check if the API server is reachable."""
        return self.health() is not None

    def get_recent_alerts(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get recent alerts from the API."""
        try:
            resp = httpx.get(f"{self.base_url}/alerts/recent?limit={limit}", timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Get recent alerts failed: %s", e)
            return []

    def retrain_model(self) -> dict[str, Any] | None:
        """Trigger model retraining via API."""
        try:
            resp = httpx.post(f"{self.base_url}/retrain", timeout=120.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error("Model retraining failed: %s", e)
            return None

    def get_scheduler_jobs(self) -> list[dict[str, Any]]:
        """Get scheduler jobs from the API."""
        try:
            resp = httpx.get(f"{self.base_url}/scheduler/jobs", timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("Get scheduler jobs failed: %s", e)
            return []



def load_alerts_from_disk(limit: int = 200) -> pd.DataFrame:
    """Load alerts from the JSONL file on disk."""
    alerts_file = Path("data/alerts.jsonl")
    if not alerts_file.exists():
        return pd.DataFrame()

    alerts = []
    for line in alerts_file.read_text().splitlines():
        if line.strip():
            try:
                alerts.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not alerts:
        return pd.DataFrame()

    df = pd.DataFrame(alerts)
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", ascending=False)
    return df.head(limit)


def load_model_info_from_disk() -> dict[str, Any] | None:
    """Load model info from disk."""
    meta_file = Path("models/hybrid_detector/ensemble_meta.json")
    if meta_file.exists():
        return json.loads(meta_file.read_text())
    return None
