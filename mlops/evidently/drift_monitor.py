"""
mlops/evidently/drift_monitor.py
=================================
Evidently AI–based drift monitoring for the Intelligent Real-Time Anomaly
Detection platform.

Classes
-------
DriftResult        – lightweight dataclass returned by every detect_drift call
DataDriftDetector  – monitors feature distribution drift via DataDriftPreset
ModelDriftDetector – monitors prediction/anomaly-score distribution drift
DriftMonitor       – high-level façade that composes both detectors
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Evidently imports (v0.4.x API)
# ---------------------------------------------------------------------------
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import (
    ColumnDriftMetric,
    DatasetDriftMetric,
    DatasetMissingValuesSummaryMetric,
)
from evidently.report import Report

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
LOG_DIR = Path(os.getenv("LOG_DIR", "mlops/evidently/logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Structured JSON log file
_json_log_path = LOG_DIR / "drift_events.jsonl"


def _write_json_log(record: dict[str, Any]) -> None:
    """Append a single JSON line to the structured event log."""
    with _json_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


# ---------------------------------------------------------------------------
# Reports directory
# ---------------------------------------------------------------------------
REPORTS_DIR = Path(os.getenv("EVIDENTLY_REPORTS_DIR", "mlops/evidently/reports"))
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Drift threshold
# ---------------------------------------------------------------------------
DRIFT_SCORE_THRESHOLD: float = float(os.getenv("DRIFT_SCORE_THRESHOLD", "0.3"))


# ---------------------------------------------------------------------------
# DriftResult dataclass
# ---------------------------------------------------------------------------
@dataclass
class DriftResult:
    """
    Encapsulates the outcome of a single drift-detection run.

    Attributes
    ----------
    run_id            : Unique identifier for this detection run.
    detector_type     : "data" or "model".
    drift_detected    : True when drift_score exceeds the configured threshold.
    drift_score       : Aggregate drift score in [0, 1].
    drifted_features  : List of column names whose individual drift metric fired.
    report_path       : Absolute path to the saved HTML report.
    json_report_path  : Absolute path to the saved JSON report.
    threshold         : The threshold used for this run.
    timestamp         : ISO-8601 UTC timestamp of the run.
    metadata          : Arbitrary extra key/value pairs (model version, etc.).
    """

    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    detector_type: str = "data"
    drift_detected: bool = False
    drift_score: float = 0.0
    drifted_features: list[str] = field(default_factory=list)
    report_path: str = ""
    json_report_path: str = ""
    threshold: float = DRIFT_SCORE_THRESHOLD
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary representation."""
        return asdict(self)

    def should_retrain(self) -> bool:
        """Return True when this result warrants triggering a retraining job."""
        return self.drift_score > DRIFT_SCORE_THRESHOLD


# ---------------------------------------------------------------------------
# DataDriftDetector
# ---------------------------------------------------------------------------
class DataDriftDetector:
    """
    Monitors feature-distribution drift between a reference dataset and the
    current (live) dataset using Evidently's ``DataDriftPreset``.

    Parameters
    ----------
    column_mapping : ColumnMapping | None
        Optional Evidently ColumnMapping that describes target, prediction,
        numerical/categorical features, etc.
    drift_share_threshold : float
        Fraction of columns allowed to drift before the dataset-level flag is
        set (passed to DataDriftPreset stattest_threshold).
    """

    def __init__(
        self,
        column_mapping: ColumnMapping | None = None,
        drift_share_threshold: float = 0.5,
    ) -> None:
        self._column_mapping = column_mapping or ColumnMapping()
        self._drift_share_threshold = drift_share_threshold
        self._logger = logging.getLogger(self.__class__.__name__)

    # ------------------------------------------------------------------
    def detect_drift(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> DriftResult:
        """
        Run data drift detection and persist HTML + JSON reports.

        Parameters
        ----------
        reference_df : pd.DataFrame
            Historical reference data (baseline distribution).
        current_df   : pd.DataFrame
            Current production data window to evaluate.
        metadata     : dict, optional
            Arbitrary metadata stored in DriftResult (e.g. model version).

        Returns
        -------
        DriftResult
            Populated with drift scores, drifted feature names, and report paths.
        """
        self._logger.info(
            "DataDriftDetector.detect_drift called — ref=%d rows, cur=%d rows",
            len(reference_df),
            len(current_df),
        )

        result = DriftResult(detector_type="data", metadata=metadata or {})

        report = Report(
            metrics=[
                DataDriftPreset(drift_share=self._drift_share_threshold),
                DatasetMissingValuesSummaryMetric(),
            ]
        )
        report.run(
            reference_data=reference_df,
            current_data=current_df,
            column_mapping=self._column_mapping,
        )

        # ---- Persist reports -----------------------------------------
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        html_path = REPORTS_DIR / f"data_drift_{timestamp_str}_{result.run_id[:8]}.html"
        json_path = REPORTS_DIR / f"data_drift_{timestamp_str}_{result.run_id[:8]}.json"

        report.save_html(str(html_path))
        report_dict = report.as_dict()
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(report_dict, fh, indent=2, default=str)

        result.report_path = str(html_path.resolve())
        result.json_report_path = str(json_path.resolve())

        # ---- Extract metrics -----------------------------------------
        result.drift_score, result.drifted_features = self._extract_drift_metrics(
            report_dict
        )
        result.drift_detected = result.drift_score > result.threshold

        self._logger.info(
            "DataDrift run_id=%s | score=%.4f | drifted=%s | detected=%s",
            result.run_id,
            result.drift_score,
            result.drifted_features,
            result.drift_detected,
        )
        _write_json_log(result.to_dict())
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _extract_drift_metrics(
        report_dict: dict[str, Any],
    ) -> tuple[float, list[str]]:
        """
        Parse Evidently's report dict to extract the aggregate drift score and
        the list of individual drifted columns.

        Returns
        -------
        tuple[float, list[str]]
            (aggregate_drift_score, drifted_column_names)
        """
        aggregate_score: float = 0.0
        drifted_features: list[str] = []

        try:
            metrics: list[dict] = report_dict.get("metrics", [])
            for metric in metrics:
                metric_id: str = metric.get("metric", "")
                result_payload: dict = metric.get("result", {})

                if "DatasetDriftMetric" in metric_id:
                    aggregate_score = float(
                        result_payload.get("drift_share", 0.0)
                    )

                if "ColumnDriftMetric" in metric_id or "DataDrift" in metric_id:
                    # Per-column drift results live under result.drift_by_columns
                    drift_by_cols: dict = result_payload.get(
                        "drift_by_columns", {}
                    )
                    for col_name, col_result in drift_by_cols.items():
                        if col_result.get("drift_detected", False):
                            drifted_features.append(col_name)

        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to parse drift report dict: %s", exc)

        return aggregate_score, list(set(drifted_features))


# ---------------------------------------------------------------------------
# ModelDriftDetector
# ---------------------------------------------------------------------------
class ModelDriftDetector:
    """
    Monitors drift in the model's *output* distribution — specifically the
    anomaly score column — between a reference window and the current window.

    This is useful for detecting silent failures where inputs look fine but
    prediction behaviour changes (e.g. the model starts over-flagging).

    Parameters
    ----------
    prediction_column : str
        Name of the column containing anomaly scores (float in [0, 1]).
    target_column     : str | None
        Optional ground-truth label column for supervised drift metrics.
    column_mapping    : ColumnMapping | None
        Evidently ColumnMapping; auto-configured if not provided.
    """

    def __init__(
        self,
        prediction_column: str = "anomaly_score",
        target_column: str | None = None,
        column_mapping: ColumnMapping | None = None,
    ) -> None:
        self._prediction_column = prediction_column
        self._target_column = target_column
        if column_mapping is not None:
            self._column_mapping = column_mapping
        else:
            cm = ColumnMapping()
            cm.prediction = prediction_column
            if target_column:
                cm.target = target_column
            self._column_mapping = cm
        self._logger = logging.getLogger(self.__class__.__name__)

    # ------------------------------------------------------------------
    def detect_drift(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> DriftResult:
        """
        Run model-output drift detection and persist reports.

        Parameters
        ----------
        reference_df : pd.DataFrame
            Reference data including anomaly_score column from the champion model.
        current_df   : pd.DataFrame
            Current data including anomaly_score from the live model.
        metadata     : dict, optional
            Extra metadata (model_version, champion_version, etc.).

        Returns
        -------
        DriftResult
            Populated result with detector_type="model".
        """
        self._logger.info(
            "ModelDriftDetector.detect_drift — ref=%d, cur=%d",
            len(reference_df),
            len(current_df),
        )
        result = DriftResult(detector_type="model", metadata=metadata or {})

        metrics_list = [
            ColumnDriftMetric(column_name=self._prediction_column),
        ]

        report = Report(metrics=metrics_list)
        report.run(
            reference_data=reference_df,
            current_data=current_df,
            column_mapping=self._column_mapping,
        )

        # ---- Persist -------------------------------------------------
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        html_path = REPORTS_DIR / f"model_drift_{timestamp_str}_{result.run_id[:8]}.html"
        json_path = REPORTS_DIR / f"model_drift_{timestamp_str}_{result.run_id[:8]}.json"

        report.save_html(str(html_path))
        report_dict = report.as_dict()
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(report_dict, fh, indent=2, default=str)

        result.report_path = str(html_path.resolve())
        result.json_report_path = str(json_path.resolve())

        # ---- Score ---------------------------------------------------
        result.drift_score, result.drifted_features = (
            self._extract_prediction_drift(report_dict)
        )
        result.drift_detected = result.drift_score > result.threshold

        self._logger.info(
            "ModelDrift run_id=%s | score=%.4f | detected=%s",
            result.run_id,
            result.drift_score,
            result.drift_detected,
        )
        _write_json_log(result.to_dict())
        return result

    # ------------------------------------------------------------------
    def _extract_prediction_drift(
        self, report_dict: dict[str, Any]
    ) -> tuple[float, list[str]]:
        """Parse the ColumnDriftMetric result for the prediction column."""
        drift_score: float = 0.0
        drifted: list[str] = []
        try:
            for metric in report_dict.get("metrics", []):
                if "ColumnDriftMetric" in metric.get("metric", ""):
                    result_payload = metric.get("result", {})
                    drift_score = float(result_payload.get("drift_score", 0.0))
                    if result_payload.get("drift_detected", False):
                        drifted.append(self._prediction_column)
                    break
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to parse model-drift report: %s", exc)
        return drift_score, drifted


# ---------------------------------------------------------------------------
# DriftMonitor — high-level façade
# ---------------------------------------------------------------------------
class DriftMonitor:
    """
    High-level façade that composes :class:`DataDriftDetector` and
    :class:`ModelDriftDetector` into a single entry-point.

    Typical usage
    -------------
    >>> monitor = DriftMonitor()
    >>> data_result  = monitor.detect_data_drift(ref_df, cur_df)
    >>> model_result = monitor.detect_model_drift(ref_pred_df, cur_pred_df)
    >>> combined     = monitor.detect_drift(ref_df, cur_df)

    Parameters
    ----------
    prediction_column    : str
        Column name for anomaly scores used by ModelDriftDetector.
    target_column        : str | None
        Optional ground-truth label column.
    column_mapping       : ColumnMapping | None
        Shared ColumnMapping for DataDriftDetector.
    drift_share_threshold: float
        Passed to DataDriftDetector.
    """

    def __init__(
        self,
        prediction_column: str = "anomaly_score",
        target_column: str | None = None,
        column_mapping: ColumnMapping | None = None,
        drift_share_threshold: float = 0.5,
    ) -> None:
        self._data_detector = DataDriftDetector(
            column_mapping=column_mapping,
            drift_share_threshold=drift_share_threshold,
        )
        self._model_detector = ModelDriftDetector(
            prediction_column=prediction_column,
            target_column=target_column,
        )
        self._logger = logging.getLogger(self.__class__.__name__)

    # ------------------------------------------------------------------
    def detect_drift(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> DriftResult:
        """
        Run *both* data-drift and model-drift detection and return the
        result with the *higher* drift score so downstream components only
        need to check one object.

        Parameters
        ----------
        reference_df : pd.DataFrame
            Reference dataset (must include feature columns AND anomaly_score).
        current_df   : pd.DataFrame
            Current dataset window (same schema as reference_df).
        metadata     : dict, optional
            Forwarded to both sub-detectors.

        Returns
        -------
        DriftResult
            The result with the higher drift_score; drift_detected reflects
            whether *either* detector triggered.
        """
        data_result = self.detect_data_drift(reference_df, current_df, metadata)
        model_result = self.detect_model_drift(reference_df, current_df, metadata)

        # Combine: pick the result with the higher score, but carry all drifted features
        if model_result.drift_score >= data_result.drift_score:
            combined = model_result
            combined.drifted_features = list(
                set(model_result.drifted_features + data_result.drifted_features)
            )
        else:
            combined = data_result
            combined.drifted_features = list(
                set(data_result.drifted_features + model_result.drifted_features)
            )

        combined.drift_detected = (
            data_result.drift_detected or model_result.drift_detected
        )
        combined.detector_type = "combined"

        self._logger.info(
            "CombinedDrift | score=%.4f | detected=%s | features=%s",
            combined.drift_score,
            combined.drift_detected,
            combined.drifted_features,
        )
        _write_json_log({**combined.to_dict(), "combined": True})
        return combined

    # ------------------------------------------------------------------
    def detect_data_drift(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> DriftResult:
        """Delegate to :class:`DataDriftDetector`."""
        return self._data_detector.detect_drift(reference_df, current_df, metadata)

    # ------------------------------------------------------------------
    def detect_model_drift(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> DriftResult:
        """Delegate to :class:`ModelDriftDetector`."""
        return self._model_detector.detect_drift(reference_df, current_df, metadata)


# ---------------------------------------------------------------------------
# CLI smoke-test (python -m mlops.evidently.drift_monitor)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(42)
    ref = pd.DataFrame(
        {
            "temperature": rng.normal(70, 5, 500),
            "vibration": rng.normal(0.5, 0.1, 500),
            "pressure": rng.normal(100, 10, 500),
            "anomaly_score": rng.uniform(0, 0.3, 500),
        }
    )
    cur = pd.DataFrame(
        {
            "temperature": rng.normal(80, 8, 200),   # shifted
            "vibration": rng.normal(0.5, 0.1, 200),
            "pressure": rng.normal(100, 10, 200),
            "anomaly_score": rng.uniform(0.2, 0.8, 200),  # shifted
        }
    )

    monitor = DriftMonitor(prediction_column="anomaly_score")
    result = monitor.detect_drift(ref, cur, metadata={"model_version": "v1.2.0"})
    print(json.dumps(result.to_dict(), indent=2, default=str))
    print(f"\nShould retrain: {result.should_retrain()}")
