"""
retrain_job.py
==============
Automated retraining job logic for the MLOps pipeline.
Loads the full dataset, performs feature engineering grouped by sensor to avoid scrambling,
trains the hybrid anomaly detector, evaluates the model, saves all artifacts,
and logs the results to a JSON report.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score

from config import MODELS_DIR, DATA_DIR, REPORTS_DIR
from feature_store.transformations.feature_engineering import build_feature_pipeline
from ai_models.anomaly_detector.ensemble import HybridAnomalyDetector

logger = logging.getLogger(__name__)


def retrain_model_job() -> dict[str, Any]:
    """
    Executes the model retraining pipeline.
    
    Returns
    -------
    dict
        Dictionary containing execution summary, status, and metrics.
    """
    logger.info("Starting automated model retraining job...")
    t0 = time.time()
    
    data_path = DATA_DIR / "sample_iot_data.csv"
    labels_path = DATA_DIR / "sample_iot_labels.csv"
    
    if not data_path.exists():
        logger.error("Retraining failed: Data file %s not found.", data_path)
        return {
            "status": "failed",
            "error": f"Data file {data_path} not found.",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
    try:
        # 1. Load Data
        df = pd.read_csv(data_path, parse_dates=["timestamp"]).sort_values("timestamp")
        y = np.zeros(len(df), dtype=int)
        
        if labels_path.exists():
            y_df = pd.read_csv(labels_path)
            y = y_df["label"].astype(int).values
            
        n_samples = min(len(df), len(y))
        df = df.iloc[:n_samples]
        y = y[:n_samples]
        
        # 2. Build and fit pipeline globally
        feature_cols = [
            "temperature", "pressure", "vibration", "humidity",
            "current_draw", "voltage", "rpm", "flow_rate"
        ]
        pipeline = build_feature_pipeline(
            sensor_columns=feature_cols,
            include_fourier=True,
            include_cross_corr=True
        )
        
        # Fit pipeline on flat features (ignoring timestamp and sensor_id for fitting statistics)
        df_for_fit = df.drop(columns=["timestamp", "sensor_id"], errors="ignore")
        pipeline.fit(df_for_fit)
        
        # 3. Transform group-by-group (by sensor_id)
        groups = []
        for sensor_id, group in df.groupby("sensor_id"):
            group_sorted = group.sort_values("timestamp").set_index("timestamp")
            group_features = group_sorted.drop(columns=["sensor_id"], errors="ignore")
            
            # Transform and clean Infs/NaNs
            transformed = pipeline.transform(group_features)
            transformed = transformed.replace([np.inf, -np.inf], np.nan)
            transformed = transformed.fillna(0.0)
            
            transformed["sensor_id"] = sensor_id
            transformed["label"] = y[group.index]
            transformed = transformed.reset_index()
            groups.append(transformed)
            
        df_transformed = pd.concat(groups, ignore_index=True).sort_values(["timestamp", "sensor_id"])
        y_aligned = df_transformed["label"].values
        X_df = df_transformed.drop(columns=["timestamp", "sensor_id", "label"])
        X = X_df.values.astype(np.float32)
        
        feature_names = list(X_df.columns)
        
        # Save pipeline and feature names
        pipeline_path = MODELS_DIR / "feature_pipeline.pkl"
        joblib.dump(pipeline, pipeline_path, compress=3)
        
        feat_names_path = MODELS_DIR / "feature_names.json"
        with open(feat_names_path, "w") as f:
            json.dump(feature_names, f, indent=2)
            
        # 4. Train-Test Split (Normal samples only for training)
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_aligned, test_size=0.20, random_state=42, stratify=y_aligned
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
        )
        
        X_train_normal = X_train[y_train == 0]
        
        # 5. Train Ensemble Detector
        detector = HybridAnomalyDetector(
            w_isolation_forest=0.6,
            w_lof=0.4,
            default_threshold=0.5
        )
        detector.fit(X_train_normal, feature_names=feature_names)
        
        # 6. Calibrate weights
        if y_val.sum() > 0:
            detector.calibrate_weights(X_val, y_val, metric="f1")
            
        # 7. Evaluate
        test_proba = detector.predict_proba(X_test)
        test_preds = detector.predict(X_test)
        
        metrics = {
            "precision": float(precision_score(y_test, test_preds, zero_division=0)),
            "recall": float(recall_score(y_test, test_preds, zero_division=0)),
            "f1": float(f1_score(y_test, test_preds, zero_division=0)),
            "auc_roc": float(roc_auc_score(y_test, test_proba)),
            "average_precision": float(average_precision_score(y_test, test_proba)),
        }
        
        # 8. Save Model
        model_dir = MODELS_DIR / "hybrid_detector"
        detector.save(model_dir)
        
        duration = time.time() - t0
        report = {
            "status": "success",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "execution_time_seconds": round(duration, 2),
            "samples_count": len(df),
            "feature_count": len(feature_names),
            "metrics": metrics,
            "weights": {
                "isolation_forest": detector.w_isolation_forest,
                "lof": detector.w_lof
            }
        }
        
        # Write reports
        for path in [REPORTS_DIR / "retrain_report.json", MODELS_DIR / "retrain_report.json"]:
            with open(path, "w") as f:
                json.dump(report, f, indent=2)
                
        logger.info("Model retrained successfully in %.2fs. F1-Score: %.4f", duration, metrics["f1"])
        return report
        
    except Exception as e:
        logger.exception("Retraining failed due to exception:")
        return {
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = retrain_model_job()
    print(json.dumps(result, indent=2))
