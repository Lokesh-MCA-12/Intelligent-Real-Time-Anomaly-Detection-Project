"""
run_scheduler.py
================
Entry point for the lightweight scheduler service.
Starts APScheduler with configured jobs.
"""

import logging
import signal
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler.lightweight_scheduler import LightweightScheduler, setup_anomaly_detection_jobs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("scheduler")


def main():
    """Start the scheduler service."""
    logger.info("=" * 60)
    logger.info("  Lightweight Anomaly Detection - Scheduler Service")
    logger.info("=" * 60)

    # Create scheduler
    scheduler = LightweightScheduler(data_dir="data/scheduler")

    # Setup jobs
    setup_anomaly_detection_jobs(scheduler)

    # Handle shutdown
    def shutdown(signum, frame):
        logger.info("Shutdown signal received")
        scheduler.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Start scheduler
    scheduler.start()
    logger.info("Scheduler started. Press Ctrl+C to stop.")

    # Keep running
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        scheduler.stop()
        logger.info("Scheduler stopped")


if __name__ == "__main__":
    main()
