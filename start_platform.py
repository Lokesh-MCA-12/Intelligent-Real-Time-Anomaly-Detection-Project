"""
start_platform.py
=================
Unified production-grade launcher for the Intelligent Real-Time Anomaly Detection Platform.
Performs preflight checks, trains the model if missing, and launches:
  1. FastAPI API Server (port 8000)
  2. Live Data Simulator (generates in-memory streaming data)
  3. Task Scheduler (data quality, drift detection, and daily checks)
  4. Streamlit Dashboard (port 8501)
Handles graceful shutdown of all services on Ctrl+C.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import subprocess
import threading
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import config, MODELS_DIR, DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("platform_launcher")

# Graceful shutdown event
_shutdown = threading.Event()


def _handle_signal(signum, frame):
    logger.info("Shutdown signal received")
    _shutdown.set()


def run_preflight_checks(force_retrain: bool = False) -> bool:
    """Run preflight configuration checks."""
    logger.info("Running preflight checks...")
    
    # Check virtual environment
    python_exe = Path("venv/Scripts/python.exe")
    if not python_exe.exists():
        logger.warning("Virtual environment not found at venv/Scripts/python.exe. Using current python interpreter.")
        python_exe = Path(sys.executable)
        
    # Check env variables
    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        logger.warning("⚠️  GROQ_API_KEY is not set in environment or .env file. RAG explainer will use template fallbacks.")
    else:
        logger.info("✅ GROQ_API_KEY found (length: %d)", len(groq_key))
        
    # Check if model exists
    model_dir = MODELS_DIR / "hybrid_detector"
    pipeline_file = MODELS_DIR / "feature_pipeline.pkl"
    feature_names_file = MODELS_DIR / "feature_names.json"
    
    model_exists = model_dir.exists() and pipeline_file.exists() and feature_names_file.exists()
    
    if force_retrain or not model_exists:
        if force_retrain:
            logger.info("Retraining requested via --retrain option.")
        else:
            logger.info("No trained model found. Launching training job...")
            
        # Run training
        try:
            cmd = [str(python_exe), "run_training.py"]
            subprocess.run(cmd, check=True)
            logger.info("✅ Training completed successfully.")
        except subprocess.CalledProcessError as e:
            logger.error("❌ Model training failed: %s", e)
            return False
    else:
        logger.info("✅ Pre-trained model and feature pipeline found. Skipping training.")
        
    return True


def start_api_server(python_exe: str, api_port: int) -> subprocess.Popen:
    """Start FastAPI server in a subprocess."""
    logger.info("Starting API server on port %d...", api_port)
    cmd = [
        python_exe, "-m", "uvicorn", 
        "ai_models.api.main:app", 
        "--host", "0.0.0.0", 
        "--port", str(api_port)
    ]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(cmd, env=env)
    return proc


def start_dashboard(python_exe: str, dashboard_port: int) -> subprocess.Popen:
    """Start Streamlit dashboard in a subprocess."""
    logger.info("Starting Streamlit Dashboard on port %d...", dashboard_port)
    cmd = [
        python_exe, "-m", "streamlit", "run", 
        "dashboard/streamlit_app.py", 
        "--server.port", str(dashboard_port),
        "--server.headless", "true"
    ]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(cmd, env=env)
    return proc


def start_simulator() -> threading.Thread:
    """Start in-memory sensor simulator in a daemon thread."""
    logger.info("Starting real-time data simulator...")
    from data_pipeline.streaming.lightweight_stream import get_stream, StreamProducer
    from data_pipeline.kafka.producer.lightweight_simulator import IoTSensorSimulator
    
    stream = get_stream()
    producer = StreamProducer(stream)
    simulator = IoTSensorSimulator(producer=producer)
    
    t = threading.Thread(target=simulator.run, name="simulator-thread", daemon=True)
    t.start()
    logger.info("Simulator running in background thread.")
    return t


def start_scheduler() -> Any:
    """Start task scheduler in a background thread."""
    logger.info("Starting background task scheduler...")
    from scheduler.lightweight_scheduler import LightweightScheduler, setup_anomaly_detection_jobs
    
    scheduler = LightweightScheduler(data_dir="data/scheduler")
    setup_anomaly_detection_jobs(scheduler)
    scheduler.start()
    logger.info("Scheduler running in background.")
    return scheduler


def main():
    parser = argparse.ArgumentParser(description="Start the Anomaly Detection Platform")
    parser.add_argument("--retrain", action="store_true", help="Force retrain model on startup")
    args = parser.parse_args()
    
    # Handle termination signals gracefully
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    
    print("\n" + "=" * 70)
    print("  🚀 Starting Intelligent Real-Time Anomaly Detection Platform")
    print("  Stack: FastAPI + Streamlit + APScheduler + scikit-learn")
    print("=" * 70 + "\n")
    
    # 1. Preflight
    if not run_preflight_checks(force_retrain=args.retrain):
        logger.error("Preflight checks failed. Exiting.")
        sys.exit(1)
        
    python_exe = "venv/Scripts/python.exe"
    if not Path(python_exe).exists():
        python_exe = sys.executable

    # 2. Start Services
    api_proc = None
    dashboard_proc = None
    scheduler = None
    
    try:
        # Start API
        api_proc = start_api_server(python_exe, config.api_port)
        time.sleep(2)
        
        # Start Dashboard
        dashboard_proc = start_dashboard(python_exe, config.dashboard_port)
        time.sleep(2)
        
        # Start Simulator (in-process thread)
        start_simulator()
        
        # Start Scheduler (in-process thread)
        scheduler = start_scheduler()
        
        print("\n" + "=" * 70)
        print("  🎉 Platform successfully launched!")
        print(f"  API Docs:  http://localhost:{config.api_port}/docs")
        print(f"  Dashboard: http://localhost:{config.dashboard_port}")
        print("  Press Ctrl+C to terminate all services.")
        print("=" * 70 + "\n")
        
        # Keep running
        while not _shutdown.is_set():
            # Check if subprocesses are still alive
            if api_proc.poll() is not None:
                logger.error("API server subprocess exited unexpectedly with code %d", api_proc.returncode)
                break
            if dashboard_proc.poll() is not None:
                logger.error("Dashboard subprocess exited unexpectedly with code %d", dashboard_proc.returncode)
                break
            _shutdown.wait(timeout=1.0)
            
    except KeyboardInterrupt:
        pass
    except Exception as e:
        logger.exception("An error occurred during platform execution:")
    finally:
        logger.info("Shutting down all services...")
        
        # Stop scheduler
        if scheduler:
            try:
                scheduler.stop()
            except Exception as e:
                logger.error("Error stopping scheduler: %s", e)
                
        # Stop data simulator shutdown event
        from data_pipeline.kafka.producer.lightweight_simulator import _shutdown_event as sim_shutdown
        sim_shutdown.set()
        
        # Terminate API
        if api_proc and api_proc.poll() is None:
            logger.info("Stopping API server...")
            api_proc.terminate()
            try:
                api_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                api_proc.kill()
                
        # Terminate Dashboard
        if dashboard_proc and dashboard_proc.poll() is None:
            logger.info("Stopping dashboard server...")
            dashboard_proc.terminate()
            try:
                dashboard_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                dashboard_proc.kill()
                
        logger.info("All services shut down. Good bye!")


if __name__ == "__main__":
    main()
