"""
train.py
========
Complete training script for the Hybrid Anomaly Detection ensemble.

Pipeline
--------
1. Load data from CSV (or Delta Lake when available).
2. Apply the feature engineering pipeline.
3. Split into normal training set and a labelled evaluation set.
4. Train ``IsolationForestDetector`` and ``AnomalyAutoEncoder``.
5. Calibrate ensemble weights on validation data.
6. Evaluate on hold-out test set.
7. Log everything to MLflow (parameters, metrics, artefacts, model).
8. Register the best model in the MLflow Model Registry.

CLI Usage::

    python train.py \\
        --data-path data/sample_iot_data.csv \\
        --labels-path data/sample_iot_labels.csv \\
        --mlflow-uri http://localhost:5000 \\
        --experiment-name anomaly-detection \\
        --ae-epochs 100 \\
        --ae-lr 0.001 \\
        --if-n-estimators 200 \\
        --contamination 0.05 \\
        --val-split 0.15 \\
        --test-split 0.15 \\
        --register-model \\
        --output-dir models/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Allow running from the repo root without installing the package
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from feature_store.transformations.feature_engineering import build_feature_pipeline
from ai_models.anomaly_detector.autoencoder import AnomalyAutoEncoder, make_dataloader
from ai_models.anomaly_detector.isolation_forest import IsolationForestDetector
from ai_models.anomaly_detector.ensemble import HybridAnomalyDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("train")

# Default sensor feature columns
SENSOR_COLS: list[str] = [
    "temperature", "pressure", "vibration", "humidity",
    "current_draw", "voltage", "rpm", "flow_rate",
]


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------


def load_data(
    data_path: str | Path,
    labels_path: str | Path | None = None,
    timestamp_col: str = "timestamp",
    sensor_id_col: str = "sensor_id",
) -> tuple[pd.DataFrame, pd.Series | None]:
    """
    Load IoT sensor data and optional labels from CSV files.

    For production use with Delta Lake replace the CSV read with::

        from delta import DeltaTable
        df = spark.read.format("delta").load(data_path).toPandas()

    Parameters
    ----------
    data_path : str | Path
        Path to the feature CSV file.
    labels_path : str | Path | None
        Path to the labels CSV file (column ``label``: 1=anomaly, 0=normal).
        If None, returns ``None`` for labels.
    timestamp_col : str
        Name of the timestamp column.
    sensor_id_col : str
        Name of the sensor-ID column.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series | None]
        Feature DataFrame (indexed by timestamp) and optional label Series.
    """
    logger.info("Loading data from %s", data_path)
    df = pd.read_csv(data_path, parse_dates=[timestamp_col])
    df = df.sort_values(timestamp_col)

    # Use sensor_id as an index level if present (helps with rolling stats per sensor)
    if sensor_id_col in df.columns:
        df = df.set_index([timestamp_col, sensor_id_col])
    else:
        df = df.set_index(timestamp_col)

    labels: pd.Series | None = None
    if labels_path is not None:
        logger.info("Loading labels from %s", labels_path)
        ldf    = pd.read_csv(labels_path)
        labels = ldf["label"].astype(int)

    logger.info("Data shape: %s | Anomaly rate: %.2f%%",
                df.shape,
                (labels.mean() * 100) if labels is not None else float("nan"))
    return df, labels


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------


def build_features(
    df: pd.DataFrame,
    fit: bool = True,
    pipeline=None,
    sensor_cols: list[str] | None = None,
):
    """
    Apply feature engineering pipeline to a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw sensor DataFrame.
    fit : bool
        Whether to fit the pipeline (True for training data).
    pipeline : sklearn.pipeline.Pipeline | None
        An existing fitted pipeline (for transform-only mode).
    sensor_cols : list[str] | None
        Sensor columns to engineer. Defaults to ``SENSOR_COLS``.

    Returns
    -------
    tuple[np.ndarray, list[str], pipeline]
        Feature matrix, feature column names, and fitted pipeline.
    """
    cols = sensor_cols or SENSOR_COLS

    if pipeline is None and not fit:
        raise ValueError("Provide a fitted pipeline when fit=False.")

    if fit:
        # Reset index to get a flat DataFrame for the pipeline
        df_flat = df.reset_index(level=-1, drop=True) if isinstance(df.index, pd.MultiIndex) else df
        pipeline = build_feature_pipeline(sensor_columns=cols, include_fourier=True, include_cross_corr=True)
        X_df = pipeline.fit_transform(df_flat)
    else:
        df_flat = df.reset_index(level=-1, drop=True) if isinstance(df.index, pd.MultiIndex) else df
        X_df = pipeline.transform(df_flat)

    feature_names = list(X_df.columns)
    X = X_df.values.astype(np.float32)
    logger.info("Feature matrix shape after engineering: %s", X.shape)
    return X, feature_names, pipeline


# ---------------------------------------------------------------------------
# Metrics Helper
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """
    Compute a comprehensive set of binary classification metrics.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_pred : np.ndarray
        Predicted binary labels.
    y_proba : np.ndarray
        Predicted anomaly probabilities.

    Returns
    -------
    dict[str, float]
        Dictionary of metric name → value.
    """
    return {
        "precision":         float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":            float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":                float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc":           float(roc_auc_score(y_true, y_proba)),
        "average_precision": float(average_precision_score(y_true, y_proba)),
        "anomaly_rate_pred": float(y_pred.mean()),
        "anomaly_rate_true": float(y_true.mean()),
    }


# ---------------------------------------------------------------------------
# MLflow Custom PyfuncModel Wrapper
# ---------------------------------------------------------------------------


class AnomalyDetectorPyfunc(mlflow.pyfunc.PythonModel):
    """
    MLflow PyfuncModel wrapper for the HybridAnomalyDetector.

    Enables model registration and serving via MLflow Model Registry.
    """

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        """
        Load sub-models from the MLflow artefact directory.

        Parameters
        ----------
        context : mlflow.pyfunc.PythonModelContext
            MLflow context containing ``artifacts`` mapping.
        """
        model_dir = context.artifacts["model_dir"]
        self.detector = HybridAnomalyDetector.load(model_dir)
        self.feature_names = json.loads(
            Path(context.artifacts["feature_names"]).read_text()
        )
        logger.info("AnomalyDetectorPyfunc loaded from %s", model_dir)

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Run inference on a pandas DataFrame.

        Parameters
        ----------
        context : mlflow.pyfunc.PythonModelContext
            MLflow context (unused at predict time).
        model_input : pd.DataFrame
            Input DataFrame with the same columns as training features.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: ``anomaly_score``, ``is_anomaly``.
        """
        X = model_input[self.feature_names].values.astype(np.float32)
        proba  = self.detector.predict_proba(X)
        labels = self.detector.predict(X)
        return pd.DataFrame({
            "anomaly_score": proba,
            "is_anomaly":    labels,
        })


# ---------------------------------------------------------------------------
# Main Training Function
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> None:
    """
    End-to-end training pipeline with MLflow tracking.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments (see :func:`build_arg_parser`).
    """
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run(run_name=f"hybrid_detector_{int(time.time())}") as run:
        run_id = run.info.run_id
        logger.info("MLflow Run ID: %s", run_id)

        # ---- 1. Log hyper-parameters ----
        mlflow.log_params({
            "ae_epochs":        args.ae_epochs,
            "ae_lr":            args.ae_lr,
            "ae_latent_dim":    args.ae_latent_dim,
            "ae_hidden_dims":   str(args.ae_hidden_dims),
            "ae_batch_size":    args.ae_batch_size,
            "if_n_estimators":  args.if_n_estimators,
            "if_contamination": args.contamination,
            "if_max_samples":   args.if_max_samples,
            "val_split":        args.val_split,
            "test_split":       args.test_split,
            "data_path":        str(args.data_path),
        })

        # ---- 2. Load data ----
        df, labels = load_data(
            args.data_path,
            labels_path=args.labels_path,
        )

        # ---- 3. Feature engineering ----
        X, feature_names, feature_pipeline = build_features(
            df, fit=True, sensor_cols=SENSOR_COLS
        )

        # Align labels with X (after index operations, lengths might differ)
        if labels is not None:
            y = labels.values[:len(X)]
        else:
            y = np.zeros(len(X), dtype=int)  # Assume all normal if no labels

        mlflow.log_param("n_features", len(feature_names))
        mlflow.log_param("n_samples",  len(X))

        # ---- 4. Train/val/test split ----
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=args.test_split, random_state=42, stratify=y if y.sum() > 1 else None
        )
        val_fraction = args.val_split / (1 - args.test_split)
        X_train_all, X_val, y_train_all, y_val = train_test_split(
            X_temp, y_temp, test_size=val_fraction, random_state=42,
            stratify=y_temp if y_temp.sum() > 1 else None
        )

        # Use only normal samples for unsupervised training
        X_normal = X_train_all[y_train_all == 0]
        logger.info("Train normal=%d | Val=%d | Test=%d", len(X_normal), len(X_val), len(X_test))

        # ---- 5. Build and train ensemble ----
        detector = HybridAnomalyDetector(
            if_kwargs={
                "n_estimators":  args.if_n_estimators,
                "contamination": args.contamination,
                "max_samples":   args.if_max_samples,
                "n_jobs":        -1,
            },
            ae_kwargs={
                "latent_dim":  args.ae_latent_dim,
                "hidden_dims": args.ae_hidden_dims,
            },
        )
        detector.fit(
            X_normal,
            feature_names=feature_names,
            ae_epochs=args.ae_epochs,
            ae_lr=args.ae_lr,
            ae_batch_size=args.ae_batch_size,
        )

        # ---- 6. Calibrate weights (if labels available for validation) ----
        if y_val.sum() > 0:
            logger.info("Calibrating ensemble weights on validation set …")
            detector.calibrate_weights(X_val, y_val, metric="f1")
            mlflow.log_params({
                "calibrated_w_if": detector.w_isolation_forest,
                "calibrated_w_ae": detector.w_autoencoder,
            })

        # ---- 7. Evaluate on validation set ----
        val_proba  = detector.predict_proba(X_val)
        val_labels = detector.predict(X_val)
        val_metrics = compute_metrics(y_val, val_labels, val_proba)
        logger.info("Validation metrics: %s", val_metrics)
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})

        # ---- 8. Evaluate on test set ----
        test_proba  = detector.predict_proba(X_test)
        test_labels = detector.predict(X_test)
        test_metrics = compute_metrics(y_test, test_labels, test_proba)
        logger.info("Test metrics: %s", test_metrics)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        # ---- 9. Save artefacts ----
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save feature pipeline and feature names
        pipeline_path = output_dir / "feature_pipeline.pkl"
        joblib.dump(feature_pipeline, pipeline_path, compress=3)

        feat_names_path = output_dir / "feature_names.json"
        feat_names_path.write_text(json.dumps(feature_names))

        metrics_path = output_dir / "test_metrics.json"
        metrics_path.write_text(json.dumps(test_metrics, indent=2))

        # Save ensemble sub-models
        model_dir = output_dir / "hybrid_detector"
        detector.save(model_dir)

        # Log artefacts to MLflow
        mlflow.log_artifact(str(pipeline_path),   artifact_path="artefacts")
        mlflow.log_artifact(str(feat_names_path), artifact_path="artefacts")
        mlflow.log_artifact(str(metrics_path),    artifact_path="artefacts")
        mlflow.log_artifact(str(model_dir / "ensemble_meta.json"),   artifact_path="model")
        mlflow.log_artifact(str(model_dir / "isolation_forest.pkl"), artifact_path="model")
        mlflow.log_artifact(str(model_dir / "autoencoder.pt"),       artifact_path="model")

        # ---- 10. Log PyfuncModel to MLflow ----
        artefact_uris = {
            "model_dir":     str(model_dir),
            "feature_names": str(feat_names_path),
        }
        pyfunc_model_info = mlflow.pyfunc.log_model(
            artifact_path="pyfunc_model",
            python_model=AnomalyDetectorPyfunc(),
            artifacts=artefact_uris,
            pip_requirements=[
                "scikit-learn>=1.4",
                "torch>=2.0",
                "numpy>=1.26",
                "pandas>=2.0",
                "joblib>=1.3",
            ],
            registered_model_name=(
                "HybridAnomalyDetector" if args.register_model else None
            ),
            input_example=pd.DataFrame(
                {name: [0.0] for name in feature_names}
            ),
        )

        logger.info("Model URI: %s", pyfunc_model_info.model_uri)
        logger.info("Training complete. Run ID: %s", run_id)


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser."""
    p = argparse.ArgumentParser(
        description="Train the Hybrid Anomaly Detection ensemble with MLflow tracking.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Data
    p.add_argument("--data-path",    type=Path, default=Path("data/sample_iot_data.csv"),
                   help="Path to sensor feature CSV")
    p.add_argument("--labels-path",  type=Path, default=Path("data/sample_iot_labels.csv"),
                   help="Path to labels CSV (column: label)")
    # MLflow
    p.add_argument("--mlflow-uri",   type=str, default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
                   help="MLflow tracking server URI")
    p.add_argument("--experiment-name", type=str, default="anomaly-detection",
                   help="MLflow experiment name")
    p.add_argument("--register-model", action="store_true",
                   help="Register the model in MLflow Model Registry after training")
    # AutoEncoder
    p.add_argument("--ae-epochs",    type=int, default=50)
    p.add_argument("--ae-lr",        type=float, default=1e-3)
    p.add_argument("--ae-latent-dim",type=int, default=16)
    p.add_argument("--ae-hidden-dims",type=int, nargs="+", default=[64, 32],
                   dest="ae_hidden_dims")
    p.add_argument("--ae-batch-size",type=int, default=256)
    # Isolation Forest
    p.add_argument("--if-n-estimators", type=int, default=200, dest="if_n_estimators")
    p.add_argument("--contamination",   type=float, default=0.05)
    p.add_argument("--if-max-samples",  default="auto", dest="if_max_samples")
    # Split
    p.add_argument("--val-split",    type=float, default=0.15)
    p.add_argument("--test-split",   type=float, default=0.15)
    # Output
    p.add_argument("--output-dir",   type=Path, default=Path("models/"),
                   help="Local directory to save model artefacts")
    return p


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train(args)
