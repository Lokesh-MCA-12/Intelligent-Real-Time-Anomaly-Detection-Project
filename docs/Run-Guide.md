# Execution and Operation Guide

## Starting the Platform
Launch all core services using the startup script:
```bash
python start_platform.py
```
This script verifies your configuration, checks for trained models, and starts:
1. The FastAPI Inference Server (port 8002).
2. The Live Data Simulator.
3. The Task Scheduler.
4. The Streamlit Dashboard (port 8501).

## Model Training
To train the anomaly detection models manually, run:
```bash
python run_training.py
```

## Stopping the Platform
Press `Ctrl + C` in the terminal where `start_platform.py` is running to shut down all background services.
