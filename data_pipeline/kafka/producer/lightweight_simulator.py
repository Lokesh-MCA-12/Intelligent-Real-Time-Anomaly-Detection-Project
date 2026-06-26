"""
lightweight_simulator.py
========================
Lightweight data simulator using in-memory streaming.
Replaces Kafka producer with thread-safe message queues.

Features:
  - IoT sensor data simulation
  - App log simulation
  - User event simulation
  - In-memory streaming (no Kafka)
"""

from __future__ import annotations

import json
import logging
import math
import random
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any

# Import lightweight stream
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from streaming.lightweight_stream import get_stream, StreamProducer

logger = logging.getLogger(__name__)


# Configuration
SENSOR_COUNT = int(__import__("os").getenv("SENSOR_COUNT", "10"))
ANOMALY_PROBABILITY = float(__import__("os").getenv("ANOMALY_PROBABILITY", "0.05"))
SENSOR_INTERVAL_S = 0.5
LOG_INTERVAL_S = 0.8
USER_EVENT_INTERVAL_S = 1.2

# Shutdown event
_shutdown_event = threading.Event()


class AnomalyType(str, Enum):
    SPIKE = "spike"
    FLATLINE = "flatline"
    DRIFT = "drift"
    NONE = "none"


@dataclass
class SensorReading:
    event_id: str
    sensor_id: str
    sensor_type: str
    value: float
    unit: str
    anomaly_type: str
    is_anomaly: bool
    location: str
    timestamp: str
    ingestion_time: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


class IoTSensorSimulator:
    """Simulates IoT sensor data with anomaly injection."""

    _SENSOR_PROFILES = [
        ("temperature", "°C", 65.0, 2.5),
        ("pressure", "bar", 4.5, 0.3),
        ("vibration", "mm/s", 12.0, 1.8),
        ("temperature", "°C", 72.0, 3.0),
        ("pressure", "bar", 5.2, 0.4),
        ("vibration", "mm/s", 9.5, 1.2),
        ("temperature", "°C", 58.0, 2.0),
        ("pressure", "bar", 3.8, 0.25),
        ("vibration", "mm/s", 15.0, 2.1),
        ("temperature", "°C", 80.0, 4.0),
    ]

    _LOCATIONS = [
        "plant-floor-A", "plant-floor-B", "rooftop-unit",
        "server-room-1", "boiler-room", "warehouse-east",
        "cooling-tower", "pump-station", "compressor-bay",
        "electrical-room",
    ]

    def __init__(self, producer: StreamProducer, sensor_count: int = SENSOR_COUNT):
        self._producer = producer
        self._sensor_count = min(sensor_count, len(self._SENSOR_PROFILES))
        self._flatline_ticks: dict[str, int] = {}
        self._drift_offset: dict[str, float] = {}
        self._tick = 0

    def run(self) -> None:
        """Main loop - publish sensor readings until shutdown."""
        logger.info("IoT sensor simulator started - %d sensors", self._sensor_count)
        
        while not _shutdown_event.is_set():
            for idx in range(self._sensor_count):
                reading = self._generate_reading(idx)
                self._producer.send(
                    topic="raw-iot-sensors",
                    key=reading.sensor_id,
                    value=reading.to_json(),
                )
            
            self._tick += 1
            _shutdown_event.wait(timeout=SENSOR_INTERVAL_S)
        
        logger.info("IoT sensor simulator stopped after %d ticks", self._tick)

    def _generate_reading(self, sensor_idx: int) -> SensorReading:
        """Generate a single sensor reading with optional anomaly."""
        profile = self._SENSOR_PROFILES[sensor_idx]
        sensor_type, unit, baseline, std_dev = profile
        sensor_id = f"sensor_{sensor_idx:02d}"
        now = datetime.now(timezone.utc)

        # Base oscillation
        phase = (self._tick % 120) * (2 * math.pi / 120)
        oscillation = std_dev * 0.5 * math.sin(phase)
        noise = random.gauss(0, std_dev * 0.3)
        value = baseline + oscillation + noise

        anomaly_type = AnomalyType.NONE

        # Flatline continuation
        remaining = self._flatline_ticks.get(sensor_id, 0)
        if remaining > 0:
            value = baseline + random.gauss(0, 0.01)
            self._flatline_ticks[sensor_id] = remaining - 1
            anomaly_type = AnomalyType.FLATLINE

        # Drift continuation
        drift = self._drift_offset.get(sensor_id, 0.0)
        if drift != 0.0:
            value += drift
            self._drift_offset[sensor_id] = drift * 0.97
            if abs(self._drift_offset[sensor_id]) < 0.05:
                self._drift_offset[sensor_id] = 0.0
            anomaly_type = AnomalyType.DRIFT

        # New anomaly injection
        if anomaly_type == AnomalyType.NONE and random.random() < ANOMALY_PROBABILITY:
            anomaly_type = random.choice([
                AnomalyType.SPIKE,
                AnomalyType.FLATLINE,
                AnomalyType.DRIFT,
            ])
            if anomaly_type == AnomalyType.SPIKE:
                direction = random.choice([-1, 1])
                value = baseline + direction * random.uniform(3.5, 5.0) * std_dev
            elif anomaly_type == AnomalyType.FLATLINE:
                self._flatline_ticks[sensor_id] = random.randint(5, 20)
                value = baseline + random.gauss(0, 0.01)
            elif anomaly_type == AnomalyType.DRIFT:
                self._drift_offset[sensor_id] = random.uniform(2.0, 4.0) * std_dev * random.choice([-1, 1])
                value += self._drift_offset[sensor_id]

        return SensorReading(
            event_id=str(uuid.uuid4()),
            sensor_id=sensor_id,
            sensor_type=sensor_type,
            value=round(value, 4),
            unit=unit,
            anomaly_type=anomaly_type.value,
            is_anomaly=anomaly_type != AnomalyType.NONE,
            location=self._LOCATIONS[sensor_idx % len(self._LOCATIONS)],
            timestamp=now.isoformat(),
            ingestion_time=now.isoformat(),
        )


def _handle_signal(signum: int, frame: Any) -> None:
    """Handle shutdown signals."""
    logger.info("Signal %d received - shutting down...", signum)
    _shutdown_event.set()


def main() -> None:
    """Entry point - start data simulator."""
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.info("=" * 70)
    logger.info("  Lightweight Anomaly Detection - Data Simulator")
    logger.info("=" * 70)

    # Get stream and producer
    stream = get_stream()
    producer = StreamProducer(stream)

    # Create simulator
    simulator = IoTSensorSimulator(producer=producer)

    # Start in thread
    thread = threading.Thread(target=simulator.run, daemon=True)
    thread.start()

    # Wait for shutdown
    try:
        while not _shutdown_event.is_set():
            _shutdown_event.wait(timeout=1.0)
    except KeyboardInterrupt:
        _shutdown_event.set()

    thread.join(timeout=5.0)
    logger.info("Simulator stopped. Stats: %s", producer.stats)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    main()
