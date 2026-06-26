"""
evaluate.py
===========
Model evaluation script for the Intelligent Real-Time Anomaly Detection platform.

This script:
  1. Loads the trained ``HybridAnomalyDetector`` from the MLflow Model Registry
     (or from a local directory as fallback).
  2. Loads test data and applies the stored feature engineering pipeline.
  3. Computes comprehensive metrics:
       - Precision, Recall, F1, AUC-ROC, Average Precision
       - Confusion matrix
       - Per-sensor anomaly rates
  4. Generates and saves a Precision-Recall curve plot.
  5. Writes a structured JSON evaluation report.

CLI Usage::

    python evaluate.py \\
        --data-path data/sample_iot_data.csv \\
        --labels-path data/sample_iot_labels.csv \\
        --model-uri models:/ HybridAnomalyDetector/Production \\
        --pipeline-path models/feature_pipeline.pkl \\
        --feature-names-path models/feature_names.json \\
        --output-dir reports/ \\
        --plot

    # Or use local model directory instead:
    python evaluate.py \\
        --model-dir models/hybrid_detector \\
        --data-path data/sample_iot_data.csv \\
        --labels-path data/sample_iot_labels.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ai_models.anomaly_detector.ensemble import HybridAnomalyDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("evaluate")

SENSOR_COLS: list[str] = [
    "temperature", "pressure", "vibration", "humidity",
    "current_draw", "voltage", "rpm", "flow_rate",
]


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------


def load_model_from_registry(model_uri: str) -> HybridAnomalyDetector:
    """
    Load the HybridAnomalyDetector via MLflow PyfuncModel.

    Parameters
    ----------
    model_uri : str
        MLflow model URI, e.g. ``"models:/HybridAnomalyDetector/Production"``
        or a run-relative URI.

    Returns
    -------
    HybridAnomalyDetector
        Loaded detector (unwrapped from Pyfunc wrapper).
    """
    import mlflow
    logger.info("Loading model from MLflow: %s", model_uri)
    pyfunc_model = mlflow.pyfunc.load_model(model_uri)
    # Access the underlying Python model
    detector: HybridAnomalyDetector = pyfunc_model._model_impl.python_model.detector
    return detector


def load_model_local(model_dir: str | Path) -> HybridAnomalyDetector:
    """
    Load the HybridAnomalyDetector from a local directory.

    Parameters
    ----------
    model_dir : str | Path
        Path to the directory written by ``HybridAnomalyDetector.save()``.

    Returns
    -------
    HybridAnomalyDetector
        Loaded detector.
    """
    logger.info("Loading model from local directory: %s", model_dir)
    return HybridAnomalyDetector.load(model_dir)


# ---------------------------------------------------------------------------
# Data Preparation
# ---------------------------------------------------------------------------


def prepare_features(
    data_path: str | Path,
    pipeline_path: str | Path | None,
    feature_names_path: str | Path | None,
    timestamp_col: str = "timestamp",
    sensor_id_col: str = "sensor_id",
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """
    Load and transform raw sensor data into a feature matrix.

    Parameters
    ----------
    data_path : str | Path
        Path to the raw sensor CSV.
    pipeline_path : str | Path | None
        Path to the serialised sklearn feature engineering pipeline.
        If None, uses raw sensor columns only.
    feature_names_path : str | Path | None
        Path to the JSON list of feature column names.
    timestamp_col : str
        Name of the timestamp column.
    sensor_id_col : str
        Name of the sensor-ID column.

    Returns
    -------
    tuple[np.ndarray, list[str], pd.DataFrame]
        Feature matrix (N, D), feature names, and the original DataFrame.
    """
    logger.info("Loading data from %s", data_path)
    df_raw = pd.read_csv(data_path, parse_dates=[timestamp_col])
    df_raw = df_raw.sort_values(timestamp_col)

    df_indexed = df_raw.set_index(timestamp_col) if timestamp_col in df_raw.columns else df_raw

    if pipeline_path and Path(pipeline_path).exists():
        logger.info("Applying feature pipeline from %s", pipeline_path)
        pipeline = joblib.load(pipeline_path)
        df_feats = pipeline.transform(df_indexed)
        feature_names = list(df_feats.columns)
        X = df_feats.values.astype(np.float32)
    else:
        logger.warning("No pipeline found; using raw sensor columns only.")
        available = [c for c in SENSOR_COLS if c in df_indexed.columns]
        X = df_indexed[available].fillna(0).values.astype(np.float32)
        feature_names = available

    if feature_names_path and Path(feature_names_path).exists():
        stored_names = json.loads(Path(feature_names_path).read_text())
        # Align columns
        X = pd.DataFrame(X, columns=feature_names).reindex(
            columns=stored_names, fill_value=0.0
        ).values.astype(np.float32)
        feature_names = stored_names

    logger.info("Feature matrix: %s", X.shape)
    return X, feature_names, df_raw


# ---------------------------------------------------------------------------
# Metric Computation
# ---------------------------------------------------------------------------


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Compute all classification and ranking metrics.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_pred : np.ndarray
        Predicted binary labels.
    y_proba : np.ndarray
        Predicted anomaly probabilities.
    threshold : float
        Decision threshold used.

    Returns
    -------
    dict
        Nested metrics dictionary.
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    precisions, recalls, pr_thresholds = precision_recall_curve(y_true, y_proba)
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)

    metrics = {
        "precision":           float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":              float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":                  float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc":             float(roc_auc_score(y_true, y_proba)),
        "average_precision":   float(average_precision_score(y_true, y_proba)),
        "threshold":           threshold,
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp),
        },
        "counts": {
            "n_total":   int(len(y_true)),
            "n_anomaly": int(y_true.sum()),
            "n_normal":  int((y_true == 0).sum()),
            "n_pred_anomaly": int(y_pred.sum()),
        },
        "roc_curve": {
            "fpr": fpr.tolist()[:50],   # truncate for JSON readability
            "tpr": tpr.tolist()[:50],
        },
        "pr_curve": {
            "precision": precisions.tolist()[:50],
            "recall":    recalls.tolist()[:50],
        },
    }
    return metrics


# ---------------------------------------------------------------------------
# Per-Sensor Anomaly Rate
# ---------------------------------------------------------------------------


def compute_per_sensor_anomaly_rates(
    df_raw: pd.DataFrame,
    y_pred: np.ndarray,
    sensor_id_col: str = "sensor_id",
) -> dict[str, float]:
    """
    Compute anomaly rate per sensor device.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Original raw DataFrame with a ``sensor_id`` column.
    y_pred : np.ndarray
        Binary anomaly predictions aligned with ``df_raw`` rows.
    sensor_id_col : str
        Column name containing sensor identifiers.

    Returns
    -------
    dict[str, float]
        Mapping of sensor_id → anomaly rate in ``[0, 1]``.
    """
    if sensor_id_col not in df_raw.columns:
        return {}

    df_eval = df_raw.copy()
    df_eval["_predicted_anomaly"] = y_pred[:len(df_eval)]
    rates = df_eval.groupby(sensor_id_col)["_predicted_anomaly"].mean()
    return {str(k): round(float(v), 6) for k, v in rates.items()}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: str | Path,
) -> None:
    """
    Save a Precision-Recall curve plot.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_proba : np.ndarray
        Predicted anomaly probabilities.
    output_path : str | Path
        File path for the saved PNG image.
    """
    precisions, recalls, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.step(recalls, precisions, where="post", color="#1f77b4", lw=2,
            label=f"AP = {ap:.3f}")
    ax.fill_between(recalls, precisions, alpha=0.2, color="#1f77b4", step="post")
    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision-Recall Curve — Hybrid Anomaly Detector", fontsize=14)
    ax.legend(fontsize=12)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("PR curve saved to %s", output_path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path,
) -> None:
    """
    Save a confusion matrix heatmap.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_pred : np.ndarray
        Predicted binary labels.
    output_path : str | Path
        File path for the saved PNG image.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Anomaly"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix — Hybrid Anomaly Detector", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved to %s", output_path)


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: str | Path,
) -> None:
    """
    Save an ROC curve plot.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_proba : np.ndarray
        Predicted anomaly probabilities.
    output_path : str | Path
        File path for the saved PNG image.
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#d62728", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curve — Hybrid Anomaly Detector", fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("ROC curve saved to %s", output_path)


# ---------------------------------------------------------------------------
# Main Evaluation Function
# ---------------------------------------------------------------------------


def evaluate(args: argparse.Namespace) -> None:
    """
    Run the full evaluation pipeline.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.
    """
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load model ----
    if args.model_uri:
        import mlflow
        mlflow.set_tracking_uri(args.mlflow_uri)
        detector = load_model_from_registry(args.model_uri)
    elif args.model_dir:
        detector = load_model_local(args.model_dir)
    else:
        raise ValueError("Provide --model-uri or --model-dir.")

    # ---- Load & engineer features ----
    X, feature_names, df_raw = prepare_features(
        data_path          = args.data_path,
        pipeline_path      = args.pipeline_path,
        feature_names_path = args.feature_names_path,
    )

    # ---- Load labels ----
    if args.labels_path and Path(args.labels_path).exists():
        ldf    = pd.read_csv(args.labels_path)
        y_true = ldf["label"].values[:len(X)].astype(int)
    else:
        logger.warning("No labels provided; using all-zero (normal) ground truth.")
        y_true = np.zeros(len(X), dtype=int)

    # ---- Run inference ----
    logger.info("Running inference on %d samples …", len(X))
    y_proba = detector.predict_proba(X)
    y_pred  = detector.predict(X)

    # ---- Metrics ----
    metrics = compute_all_metrics(y_true, y_pred, y_proba,
                                  threshold=detector.default_threshold)

    # ---- Per-sensor anomaly rates ----
    per_sensor = compute_per_sensor_anomaly_rates(df_raw, y_pred)
    metrics["per_sensor_anomaly_rates"] = per_sensor

    # ---- Save report ----
    report_path = output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(metrics, indent=2))
    logger.info("Evaluation report saved to %s", report_path)

    # ---- Plots ----
    if args.plot:
        plot_precision_recall_curve(y_true, y_proba, output_dir / "pr_curve.png")
        plot_confusion_matrix(y_true, y_pred, output_dir / "confusion_matrix.png")
        plot_roc_curve(y_true, y_proba, output_dir / "roc_curve.png")

    # ---- Summary print ----
    logger.info("=" * 60)
    logger.info("EVALUATION SUMMARY")
    logger.info("  Precision:          %.4f", metrics["precision"])
    logger.info("  Recall:             %.4f", metrics["recall"])
    logger.info("  F1:                 %.4f", metrics["f1"])
    logger.info("  AUC-ROC:            %.4f", metrics["auc_roc"])
    logger.info("  Average Precision:  %.4f", metrics["average_precision"])
    logger.info("  TP=%d  FP=%d  FN=%d  TN=%d",
                metrics["confusion_matrix"]["tp"],
                metrics["confusion_matrix"]["fp"],
                metrics["confusion_matrix"]["fn"],
                metrics["confusion_matrix"]["tn"])
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate the Hybrid Anomaly Detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Model source (mutually exclusive)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--model-uri",  type=str, default=None,
                       help="MLflow model URI, e.g. 'models:/HybridAnomalyDetector/Production'")
    group.add_argument("--model-dir",  type=Path, default=None,
                       help="Local directory of a saved HybridAnomalyDetector")
    # Data
    p.add_argument("--data-path",    type=Path, default=Path("data/sample_iot_data.csv"))
    p.add_argument("--labels-path",  type=Path, default=Path("data/sample_iot_labels.csv"))
    p.add_argument("--pipeline-path",type=Path, default=Path("models/feature_pipeline.pkl"),
                   dest="pipeline_path")
    p.add_argument("--feature-names-path", type=Path, default=Path("models/feature_names.json"),
                   dest="feature_names_path")
    # MLflow
    p.add_argument("--mlflow-uri",   type=str,
                   default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    # Output
    p.add_argument("--output-dir",   type=Path, default=Path("reports/"))
    p.add_argument("--plot",         action="store_true",
                   help="Generate and save evaluation plots")
    return p


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    evaluate(args)
