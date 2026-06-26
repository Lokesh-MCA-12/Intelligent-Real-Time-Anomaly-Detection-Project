"""
main.py
=======
Main entry point for the Lightweight Anomaly Detection Platform.
Starts API server, scheduler, and optionally the data simulator.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("main")


def start_api_server():
    """Start the FastAPI server."""
    import uvicorn
    uvicorn.run(
        "ai_models.api.main:app",
        host=config.api_host,
        port=config.api_port,
        log_level="info",
    )


def start_scheduler():
    """Start the APScheduler service."""
    from scheduler.lightweight_scheduler import LightweightScheduler, setup_anomaly_detection_jobs
    
    scheduler = LightweightScheduler(data_dir="data/scheduler")
    setup_anomaly_detection_jobs(scheduler)
    scheduler.start()
    
    return scheduler


def start_simulator():
    """Start the data simulator."""
    from data_pipeline.kafka.producer.lightweight_simulator import main as sim_main
    sim_main()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Lightweight Anomaly Detection Platform"
    )
    parser.add_argument(
        "--mode",
        choices=["api", "scheduler", "simulator", "all"],
        default="api",
        help="Service to start (default: api)",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=config.api_port,
        help=f"API port (default: {config.api_port})",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=config.dashboard_port,
        help=f"Dashboard port (default: {config.dashboard_port})",
    )
    
    args = parser.parse_args()
    config.api_port = args.api_port
    config.dashboard_port = args.dashboard_port
    
    logger.info("=" * 70)
    logger.info("  Lightweight Anomaly Detection Platform")
    logger.info("=" * 70)
    logger.info("Mode: %s", args.mode)
    logger.info("API Port: %d", args.api_port)
    logger.info("Dashboard Port: %d", args.dashboard_port)
    logger.info("=" * 70)
    
    if args.mode == "api":
        start_api_server()
    
    elif args.mode == "scheduler":
        scheduler = start_scheduler()
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            scheduler.stop()
    
    elif args.mode == "simulator":
        start_simulator()
    
    elif args.mode == "all":
        # Start scheduler in background
        scheduler = start_scheduler()
        
        # Start API in main thread
        try:
            start_api_server()
        except KeyboardInterrupt:
            scheduler.stop()
            logger.info("All services stopped")


if __name__ == "__main__":
    main()
