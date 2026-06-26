"""
mlops/retraining/retrain_trigger.py
=====================================
Automated retraining trigger service for the Intelligent Real-Time Anomaly
Detection platform.

The ``RetrainingTrigger`` polls the Evidently drift monitor on a configurable
interval (default 30 min) and fires a retraining job when any of the
configured thresholds are breached.

Trigger conditions
------------------
1. drift_score > DRIFT_SCORE_THRESHOLD  (default 0.3)
2. model_accuracy_drop > ACCURACY_DROP_THRESHOLD  (default 5 %)
3. time since last training > MAX_TRAINING_AGE_DAYS  (default 7 days)

Safeguards
----------
- Cooldown period: no retraining within COOLDOWN_HOURS of the last retrain.
- Trigger decisions are fully logged with reasoning.
- Webhook notification on every trigger.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import requests  # type: ignore[import-untyped]

# ---------------------------------------------------------------------------
# Configuration (env-driven with sensible defaults)
# ---------------------------------------------------------------------------
DRIFT_SCORE_THRESHOLD: float = float(os.getenv("DRIFT_SCORE_THRESHOLD", "0.3"))
ACCURACY_DROP_THRESHOLD: float = float(os.getenv("ACCURACY_DROP_THRESHOLD", "0.05"))
MAX_TRAINING_AGE_DAYS: int = int(os.getenv("MAX_TRAINING_AGE_DAYS", "7"))
POLL_INTERVAL_SECONDS: int = int(os.getenv("POLL_INTERVAL_SECONDS", str(30 * 60)))
COOLDOWN_HOURS: float = float(os.getenv("COOLDOWN_HOURS", "2"))

WEBHOOK_URL: str = os.getenv("RETRAIN_WEBHOOK_URL", "")
RETRAIN_JOB_SCRIPT: str = os.getenv(
    "RETRAIN_JOB_SCRIPT",
    str(Path(__file__).parent / "retrain_job.py"),
)

LOG_DIR = Path(os.getenv("LOG_DIR", "mlops/retraining/logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)
_TRIGGER_LOG = LOG_DIR / "trigger_decisions.jsonl"

STATE_FILE = Path(os.getenv("TRIGGER_STATE_FILE", "mlops/retraining/trigger_state.json"))
STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TriggerReason dataclass
# ---------------------------------------------------------------------------
@dataclass
class TriggerReason:
    """
    Records *why* a retraining was (or was not) triggered in a given cycle.

    Attributes
    ----------
    decision_id       : UUID for this evaluation cycle.
    timestamp         : UTC ISO-8601 timestamp.
    triggered         : True if retraining was initiated.
    suppressed        : True if trigger was suppressed due to cooldown.
    drift_score       : Current drift score from the drift monitor.
    drift_detected    : Whether the drift monitor flagged drift.
    accuracy_drop     : Observed model accuracy drop fraction.
    days_since_retrain: Days elapsed since the last successful retrain.
    reasons           : List of human-readable reason strings.
    cooldown_remaining: Hours remaining in the cooldown window (if suppressed).
    metadata          : Arbitrary extra data.
    """

    decision_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    triggered: bool = False
    suppressed: bool = False
    drift_score: float = 0.0
    drift_detected: bool = False
    accuracy_drop: float = 0.0
    days_since_retrain: float = 0.0
    reasons: list[str] = field(default_factory=list)
    cooldown_remaining: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict representation."""
        return asdict(self)


# ---------------------------------------------------------------------------
# TriggerState – persisted across restarts
# ---------------------------------------------------------------------------
@dataclass
class TriggerState:
    """
    Persisted state for the trigger service so it survives restarts.

    Attributes
    ----------
    last_retrain_timestamp   : ISO-8601 of the last successful retrain.
    last_poll_timestamp      : ISO-8601 of the last poll cycle.
    total_triggers           : Cumulative number of retraining triggers fired.
    total_suppressions       : Cumulative number of cooldown suppressions.
    last_model_accuracy      : Accuracy of the current champion model.
    last_training_model_ver  : String identifier of the last trained model.
    """

    last_retrain_timestamp: str | None = None
    last_poll_timestamp: str | None = None
    total_triggers: int = 0
    total_suppressions: int = 0
    last_model_accuracy: float = 0.0
    last_training_model_ver: str = "unknown"

    @classmethod
    def load(cls) -> "TriggerState":
        """Load state from the JSON state file; return defaults if absent."""
        if STATE_FILE.exists():
            try:
                data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                return cls(**data)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load trigger state: %s", exc)
        return cls()

    def save(self) -> None:
        """Persist state to the JSON state file."""
        STATE_FILE.write_text(
            json.dumps(asdict(self), indent=2, default=str), encoding="utf-8"
        )


# ---------------------------------------------------------------------------
# DriftMonitorClient – thin shim so the trigger doesn't import the full module
# ---------------------------------------------------------------------------

class DriftMonitorClient:
    """
    Thin client that calls the drift monitor, either via an HTTP API or by
    importing it in-process.

    Parameters
    ----------
    api_base_url : str | None
        If provided, calls ``GET {api_base_url}/api/drift/status``.
        If None, imports DriftMonitor and runs it locally (requires reference
        and current DataFrames to be provided).
    """

    def __init__(self, api_base_url: str | None = None) -> None:
        self._api_url = api_base_url or os.getenv("DASHBOARD_API_URL", "")

    def get_drift_status(self) -> dict[str, Any]:
        """
        Retrieve the latest drift status.

        Returns
        -------
        dict[str, Any]
            At minimum: {"drift_score": float, "drift_detected": bool}
        """
        if self._api_url:
            try:
                resp = requests.get(
                    f"{self._api_url}/api/drift/status", timeout=10
                )
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not reach drift API: %s", exc)

        # Fallback: read the latest entry from the local JSONL log
        log_path = Path("mlops/evidently/logs/drift_events.jsonl")
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            if lines:
                try:
                    return json.loads(lines[-1])
                except json.JSONDecodeError:
                    pass

        return {"drift_score": 0.0, "drift_detected": False}


# ---------------------------------------------------------------------------
# RetrainingTrigger
# ---------------------------------------------------------------------------

class RetrainingTrigger:
    """
    Polls the drift monitor and fires retraining jobs when thresholds are
    exceeded.

    Parameters
    ----------
    drift_monitor_client  : DriftMonitorClient | None
        Client used to fetch drift status. Auto-configured if None.
    retrain_callback      : Callable | None
        Optional Python callback invoked instead of subprocess for testing.
    drift_threshold       : float
        Drift score threshold (overrides env var).
    accuracy_drop_threshold: float
        Accuracy drop threshold (overrides env var).
    max_training_age_days : int
        Max days since last retrain before forced trigger.
    poll_interval_seconds : int
        Seconds between poll cycles.
    cooldown_hours        : float
        Minimum hours between retrain triggers.
    webhook_url           : str
        URL to POST trigger notifications to.

    Example
    -------
    >>> trigger = RetrainingTrigger()
    >>> trigger.run()  # blocks, polls every 30 min
    """

    def __init__(
        self,
        drift_monitor_client: DriftMonitorClient | None = None,
        retrain_callback: Callable[[dict[str, Any]], None] | None = None,
        drift_threshold: float = DRIFT_SCORE_THRESHOLD,
        accuracy_drop_threshold: float = ACCURACY_DROP_THRESHOLD,
        max_training_age_days: int = MAX_TRAINING_AGE_DAYS,
        poll_interval_seconds: int = POLL_INTERVAL_SECONDS,
        cooldown_hours: float = COOLDOWN_HOURS,
        webhook_url: str = WEBHOOK_URL,
    ) -> None:
        self._client = drift_monitor_client or DriftMonitorClient()
        self._retrain_callback = retrain_callback
        self._drift_threshold = drift_threshold
        self._accuracy_drop_threshold = accuracy_drop_threshold
        self._max_training_age_days = max_training_age_days
        self._poll_interval = poll_interval_seconds
        self._cooldown_hours = cooldown_hours
        self._webhook_url = webhook_url
        self._state = TriggerState.load()
        self._logger = logging.getLogger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Start the polling loop.  Blocks until the process is killed.
        Each cycle:
        1. Fetches drift status.
        2. Evaluates all trigger conditions.
        3. Fires retraining if warranted and not in cooldown.
        4. Sleeps for ``poll_interval_seconds``.
        """
        self._logger.info(
            "RetrainingTrigger started — interval=%ds, drift_thresh=%.2f, "
            "accuracy_drop=%.2f%%, max_age=%dd, cooldown=%.1fh",
            self._poll_interval,
            self._drift_threshold,
            self._accuracy_drop_threshold * 100,
            self._max_training_age_days,
            self._cooldown_hours,
        )
        while True:
            try:
                reason = self.evaluate()
                self._log_decision(reason)
                if reason.triggered:
                    self._fire_retraining(reason)
            except Exception as exc:  # noqa: BLE001
                self._logger.error("Poll cycle error: %s", exc, exc_info=True)

            self._logger.info(
                "Next poll in %d seconds…", self._poll_interval
            )
            time.sleep(self._poll_interval)

    # ------------------------------------------------------------------
    def evaluate(
        self,
        current_accuracy: float | None = None,
    ) -> TriggerReason:
        """
        Evaluate all trigger conditions and return a :class:`TriggerReason`.

        Parameters
        ----------
        current_accuracy : float | None
            Current model accuracy; if None, fetched from drift status payload.

        Returns
        -------
        TriggerReason
            Fully populated decision record.
        """
        now = datetime.now(timezone.utc)
        reason = TriggerReason()

        # -- Drift status -----------------------------------------------
        drift_status = self._client.get_drift_status()
        reason.drift_score = float(drift_status.get("drift_score", 0.0))
        reason.drift_detected = bool(drift_status.get("drift_detected", False))

        # -- Accuracy drop ----------------------------------------------
        if current_accuracy is not None:
            champion_acc = self._state.last_model_accuracy or current_accuracy
            reason.accuracy_drop = max(0.0, champion_acc - current_accuracy)
        else:
            reason.accuracy_drop = float(
                drift_status.get("accuracy_drop", 0.0)
            )

        # -- Age since last retrain ------------------------------------
        if self._state.last_retrain_timestamp:
            last_retrain_dt = datetime.fromisoformat(
                self._state.last_retrain_timestamp
            )
            reason.days_since_retrain = (now - last_retrain_dt).total_seconds() / 86400
        else:
            reason.days_since_retrain = float("inf")

        # -- Evaluate conditions ----------------------------------------
        trigger_reasons: list[str] = []

        if reason.drift_score > self._drift_threshold:
            trigger_reasons.append(
                f"drift_score={reason.drift_score:.4f} > threshold={self._drift_threshold}"
            )

        if reason.accuracy_drop > self._accuracy_drop_threshold:
            trigger_reasons.append(
                f"accuracy_drop={reason.accuracy_drop:.4%} > threshold={self._accuracy_drop_threshold:.4%}"
            )

        if reason.days_since_retrain > self._max_training_age_days:
            trigger_reasons.append(
                f"days_since_retrain={reason.days_since_retrain:.1f} > max={self._max_training_age_days}"
            )

        reason.reasons = trigger_reasons
        should_trigger = len(trigger_reasons) > 0

        # -- Cooldown check --------------------------------------------
        if should_trigger:
            cooldown_remaining = self._cooldown_remaining_hours(now)
            if cooldown_remaining > 0:
                reason.suppressed = True
                reason.cooldown_remaining = cooldown_remaining
                reason.triggered = False
                self._logger.info(
                    "Trigger suppressed — cooldown %.1fh remaining. Reasons: %s",
                    cooldown_remaining,
                    trigger_reasons,
                )
                self._state.total_suppressions += 1
            else:
                reason.triggered = True

        # -- Update state -----------------------------------------------
        self._state.last_poll_timestamp = now.isoformat()
        self._state.save()

        return reason

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _cooldown_remaining_hours(self, now: datetime) -> float:
        """Return hours left in the cooldown window; 0 if cooldown has passed."""
        if not self._state.last_retrain_timestamp:
            return 0.0
        last = datetime.fromisoformat(self._state.last_retrain_timestamp)
        elapsed = (now - last).total_seconds() / 3600
        remaining = self._cooldown_hours - elapsed
        return max(0.0, remaining)

    def _fire_retraining(self, reason: TriggerReason) -> None:
        """
        Invoke the retraining job.

        Uses ``retrain_callback`` if set (useful for testing), otherwise
        launches ``retrain_job.py`` as a subprocess.  Updates trigger state
        and sends a webhook notification.
        """
        self._logger.info(
            "🚀 Firing retraining — reasons: %s", reason.reasons
        )
        self._state.total_triggers += 1
        self._state.last_retrain_timestamp = datetime.now(timezone.utc).isoformat()
        self._state.save()

        job_payload = {
            "decision_id": reason.decision_id,
            "reasons": reason.reasons,
            "drift_score": reason.drift_score,
            "accuracy_drop": reason.accuracy_drop,
            "days_since_retrain": reason.days_since_retrain,
        }

        if self._retrain_callback is not None:
            try:
                self._retrain_callback(job_payload)
            except Exception as exc:  # noqa: BLE001
                self._logger.error("retrain_callback raised: %s", exc, exc_info=True)
        else:
            self._launch_subprocess(job_payload)

        self._notify_webhook(reason, success=True)

    def _launch_subprocess(self, payload: dict[str, Any]) -> None:
        """Launch retrain_job.py as a detached subprocess."""
        payload_json = json.dumps(payload)
        cmd = [
            sys.executable,
            RETRAIN_JOB_SCRIPT,
            "--trigger-payload",
            payload_json,
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
            )
            self._logger.info(
                "retrain_job.py started — PID %d", proc.pid
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.error("Failed to launch retrain subprocess: %s", exc)

    def _notify_webhook(self, reason: TriggerReason, success: bool) -> None:
        """POST a notification to the configured webhook URL."""
        if not self._webhook_url:
            return
        payload = {
            "event": "retraining_triggered" if success else "retraining_failed",
            "decision_id": reason.decision_id,
            "timestamp": reason.timestamp,
            "reasons": reason.reasons,
            "drift_score": reason.drift_score,
            "total_triggers": self._state.total_triggers,
        }
        try:
            resp = requests.post(
                self._webhook_url, json=payload, timeout=10
            )
            self._logger.info(
                "Webhook POST → %s status=%d", self._webhook_url, resp.status_code
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.warning("Webhook notification failed: %s", exc)

    def _log_decision(self, reason: TriggerReason) -> None:
        """Append the trigger decision record to the JSONL log."""
        with _TRIGGER_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(reason.to_dict(), default=str) + "\n")
        self._logger.info(
            "Decision — triggered=%s suppressed=%s reasons=%s",
            reason.triggered,
            reason.suppressed,
            reason.reasons,
        )


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Retraining trigger service")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single evaluation cycle and exit (for testing).",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=POLL_INTERVAL_SECONDS,
        help=f"Poll interval in seconds (default: {POLL_INTERVAL_SECONDS})",
    )
    args = parser.parse_args()

    trigger = RetrainingTrigger(poll_interval_seconds=args.interval)

    if args.once:
        reason = trigger.evaluate()
        print(json.dumps(reason.to_dict(), indent=2, default=str))
    else:
        trigger.run()
