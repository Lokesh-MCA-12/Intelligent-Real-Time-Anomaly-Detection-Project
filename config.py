"""
config.py
=========
Central configuration for the Lightweight Anomaly Detection Platform.
All settings are loaded from environment variables with sensible defaults.
"""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "cache"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure directories exist
for d in [DATA_DIR, MODELS_DIR, CACHE_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class GroqConfig:
    """Groq API configuration (OpenAI-compatible)."""
    api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "llama-3.3-70b-versatile"
    max_tokens: int = 1024
    temperature: float = 0.2


@dataclass
class ModelConfig:
    """Anomaly detection model configuration."""
    if_n_estimators: int = 200
    if_contamination: float = 0.05
    if_max_samples: int | str = "auto"
    lof_n_neighbors: int = 20
    default_threshold: float = 0.5


@dataclass
class DataConfig:
    """Data pipeline configuration."""
    sensor_count: int = 10
    sensor_interval_ms: int = 500
    anomaly_probability: float = 0.05
    data_dir: Path = DATA_DIR
    alerts_file: Path = field(default_factory=lambda: DATA_DIR / "alerts.jsonl")
    sensor_data_file: Path = field(default_factory=lambda: DATA_DIR / "sensor_data.csv")


@dataclass
class SchedulerConfig:
    """APScheduler configuration."""
    quality_check_interval_minutes: int = 5
    drift_check_interval_minutes: int = 30
    retrain_interval_hours: int = 24
    drift_threshold: float = 0.2


@dataclass
class AppConfig:
    """Main application configuration."""
    groq: GroqConfig = field(default_factory=GroqConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8002")))
    dashboard_port: int = field(default_factory=lambda: int(os.getenv("DASHBOARD_PORT", "8501")))
    sensor_columns: list[str] = field(default_factory=lambda: [
        "temperature", "pressure", "vibration", "humidity",
        "current_draw", "voltage", "rpm", "flow_rate",
    ])


# Global config instance
config = AppConfig()
