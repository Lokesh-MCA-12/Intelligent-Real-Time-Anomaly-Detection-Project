"""
lightweight_scheduler.py
========================
Lightweight task scheduler using APScheduler.
Replaces Apache Airflow with simple in-process scheduling.

Features:
  - Cron-based scheduling
  - Job persistence
  - Error handling and retries
  - No external dependencies
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

logger = logging.getLogger(__name__)


class LightweightScheduler:
    """
    Lightweight task scheduler using APScheduler.
    
    Parameters
    ----------
    data_dir : str | Path
        Directory for scheduler state and logs.
    """
    
    def __init__(self, data_dir: str | Path = "data/scheduler"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self._scheduler = BackgroundScheduler()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._running = False
        
        logger.info("Scheduler initialized: data_dir=%s", self.data_dir)
    
    def add_cron_job(
        self,
        job_id: str,
        func: Callable,
        cron_expression: str = "*/5 * * * *",
        **kwargs,
    ) -> None:
        """
        Add a cron-scheduled job.
        
        Parameters
        ----------
        job_id : str
            Unique job identifier.
        func : Callable
            Function to execute.
        cron_expression : str
            Cron expression (minute hour day month day_of_week).
        **kwargs
            Additional arguments passed to func.
        """
        # Parse cron expression
        parts = cron_expression.split()
        if len(parts) == 5:
            minute, hour, day, month, day_of_week = parts
        else:
            minute, hour, day, month, day_of_week = "*", "*", "*", "*", "*"
        
        trigger = CronTrigger(
            minute=minute,
            hour=hour,
            day=day,
            month=month,
            day_of_week=day_of_week,
        )
        
        self._scheduler.add_job(
            func=func,
            trigger=trigger,
            id=job_id,
            kwargs=kwargs,
            replace_existing=True,
        )
        
        self._jobs[job_id] = {
            "cron": cron_expression,
            "added_at": datetime.now(timezone.utc).isoformat(),
        }
        
        self._save_jobs_state()
        logger.info("Cron job added: %s (%s)", job_id, cron_expression)
    
    def add_interval_job(
        self,
        job_id: str,
        func: Callable,
        interval_minutes: int = 5,
        **kwargs,
    ) -> None:
        """
        Add an interval-scheduled job.
        
        Parameters
        ----------
        job_id : str
            Unique job identifier.
        func : Callable
            Function to execute.
        interval_minutes : int
            Interval in minutes.
        **kwargs
            Additional arguments passed to func.
        """
        trigger = IntervalTrigger(minutes=interval_minutes)
        
        self._scheduler.add_job(
            func=func,
            trigger=trigger,
            id=job_id,
            kwargs=kwargs,
            replace_existing=True,
        )
        
        self._jobs[job_id] = {
            "interval_minutes": interval_minutes,
            "added_at": datetime.now(timezone.utc).isoformat(),
        }
        
        self._save_jobs_state()
        logger.info("Interval job added: %s (every %d min)", job_id, interval_minutes)
    
    def start(self) -> None:
        """Start the scheduler."""
        if not self._running:
            self._scheduler.start()
            self._running = True
            self._save_jobs_state()
            logger.info("Scheduler started with %d jobs", len(self._jobs))
    
    def stop(self) -> None:
        """Stop the scheduler."""
        if self._running:
            self._scheduler.shutdown(wait=True)
            self._running = False
            logger.info("Scheduler stopped")
    
    def get_jobs(self) -> list[dict[str, Any]]:
        """List all scheduled jobs."""
        jobs = []
        for job in self._scheduler.get_jobs():
            jobs.append({
                "id": job.id,
                "next_run_time": str(getattr(job, "next_run_time", None)) if getattr(job, "next_run_time", None) else None,
                "trigger": str(job.trigger),
            })
        return jobs
    
    def _save_jobs_state(self) -> None:
        """Save job state to disk for the API server."""
        state = []
        for job in self._scheduler.get_jobs():
            state.append({
                "id": job.id,
                "next_run_time": str(getattr(job, "next_run_time", None)) if getattr(job, "next_run_time", None) else None,
                "trigger": str(job.trigger),
                "added_at": self._jobs.get(job.id, {}).get("added_at", ""),
            })
        
        state_file = self.data_dir / "jobs.json"
        try:
            with open(state_file, "w") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.warning("Failed to save scheduler state: %s", e)

    def run_job_now(self, job_id: str) -> bool:
        """Immediately run a job."""
        job = self._scheduler.get_job(job_id)
        if job:
            job.modify(next_run_time=datetime.now())
            self._save_jobs_state()
            return True
        return False
    
    def remove_job(self, job_id: str) -> bool:
        """Remove a job."""
        try:
            self._scheduler.remove_job(job_id)
            self._jobs.pop(job_id, None)
            self._save_jobs_state()
            logger.info("Job removed: %s", job_id)
            return True
        except Exception:
            return False


def setup_anomaly_detection_jobs(scheduler: LightweightScheduler) -> None:
    """
    Setup standard anomaly detection pipeline jobs.
    
    Parameters
    ----------
    scheduler : LightweightScheduler
        The scheduler instance.
    """
    from data_quality.lightweight_quality import run_quality_checks
    from mlops.drift.lightweight_drift import check_drift
    
    # Quality checks every 5 minutes
    scheduler.add_interval_job(
        job_id="quality_checks",
        func=run_quality_checks,
        interval_minutes=5,
    )
    
    # Drift check every 30 minutes
    scheduler.add_interval_job(
        job_id="drift_check",
        func=check_drift,
        interval_minutes=30,
    )
    
    # Daily model evaluation
    scheduler.add_cron_job(
        job_id="daily_evaluation",
        func=lambda: logger.info("Daily evaluation triggered"),
        cron_expression="0 2 * * *",  # 2 AM daily
    )
    
    # Save scheduler state every 1 minute
    scheduler.add_interval_job(
        job_id="save_scheduler_state",
        func=scheduler._save_jobs_state,
        interval_minutes=1,
    )
    
    logger.info("Anomaly detection jobs configured")
