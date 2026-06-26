"""
ensemble.py
===========
Lightweight Ensemble Anomaly Detector.
Replaces PyTorch AutoEncoder with scikit-learn LocalOutlierFactor.

Features:
  - IsolationForest + LocalOutlierFactor ensemble
  - No deep learning dependencies
  - Fast training and inference
  - Consistent API with previous version
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


class HybridAnomalyDetector:
    """
    Lightweight ensemble of Isolation Forest and LocalOutlierFactor.
    
    This replaces the PyTorch-based AutoEncoder with a pure sklearn approach.
    Uses LOF for novelty detection instead of reconstruction error.
    
    Parameters
    ----------
    w_isolation_forest : float
        Weight for Isolation Forest score (default 0.6).
    w_lof : float
        Weight for LocalOutlierFactor score (default 0.4).
    default_threshold : float
        Default decision threshold for binary classification.
    """
    
    def __init__(
        self,
        w_isolation_forest: float = 0.6,
        w_lof: float = 0.4,
        default_threshold: float = 0.5,
        if_kwargs: dict | None = None,
        lof_kwargs: dict | None = None,
    ) -> None:
        self.w_isolation_forest = w_isolation_forest
        self.w_lof = w_lof
        self.default_threshold = default_threshold
        self._if_kwargs = if_kwargs or {}
        self._lof_kwargs = lof_kwargs or {}
        
        # Sub-detectors
        self.isolation_forest_: IsolationForest | None = None
        self.lof_: LocalOutlierFactor | None = None
        self._if_scaler: MinMaxScaler | None = None
        self._lof_scaler: MinMaxScaler | None = None
        
        # Metadata
        self.feature_names_: list[str] | None = None
        self.calibration_history_: list[dict] = []
        
        logger.info(
            "HybridAnomalyDetector initialized: w_if=%.2f, w_lof=%.2f",
            w_isolation_forest, w_lof
        )
    
    def fit(
        self,
        X_normal: np.ndarray,
        feature_names: list[str] | None = None,
        verbose: bool = True,
    ) -> "HybridAnomalyDetector":
        """
        Fit both sub-detectors on normal training data.
        
        Parameters
        ----------
        X_normal : np.ndarray
            Normal training samples of shape (n_samples, n_features).
        feature_names : list[str] | None
            Feature column names.
        verbose : bool
            Whether to print training progress.
            
        Returns
        -------
        HybridAnomalyDetector
            Self (for method chaining).
        """
        n_samples, n_features = X_normal.shape
        self.feature_names_ = feature_names
        
        logger.info("Fitting on %d samples, %d features", n_samples, n_features)
        
        # Isolation Forest
        if_params = {
            "contamination": 0.05,
            "n_estimators": 200,
            "random_state": 42,
            "n_jobs": -1,
            **self._if_kwargs,
        }
        self.isolation_forest_ = IsolationForest(**if_params)
        self.isolation_forest_.fit(X_normal)
        logger.info("IsolationForest fitted")
        
        # Local Outlier Factor (novelty detection)
        n_neighbors = min(20, n_samples - 1)
        lof_params = {
            "n_neighbors": n_neighbors,
            "contamination": 0.05,
            "novelty": True,
            **self._lof_kwargs,
        }
        self.lof_ = LocalOutlierFactor(**lof_params)
        self.lof_.fit(X_normal)
        logger.info("LocalOutlierFactor fitted")
        
        # Calibrate score scalers independently
        raw_if = -self.isolation_forest_.score_samples(X_normal)
        self._if_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        self._if_scaler.fit(raw_if.reshape(-1, 1))
        
        raw_lof = -self.lof_.score_samples(X_normal)
        self._lof_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        self._lof_scaler.fit(raw_lof.reshape(-1, 1))
        
        logger.info("Score scalers calibrated")
        return self
    
    def calibrate_weights(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_grid: int = 21,
        metric: str = "f1",
    ) -> "HybridAnomalyDetector":
        """
        Calibrate ensemble weights using a validation set.
        
        Parameters
        ----------
        X_val : np.ndarray
            Validation feature matrix.
        y_val : np.ndarray
            True binary labels.
        n_grid : int
            Number of grid points.
        metric : str
            Metric to optimize ('f1', 'precision', 'recall').
            
        Returns
        -------
        HybridAnomalyDetector
            Self with updated weights.
        """
        self._check_fitted()
        
        from sklearn.metrics import f1_score, precision_score, recall_score
        
        raw_if = -self.isolation_forest_.score_samples(X_val)
        scaled_if = self._if_scaler.transform(raw_if.reshape(-1, 1)).ravel()
        
        raw_lof = -self.lof_.score_samples(X_val)
        scaled_lof = self._lof_scaler.transform(raw_lof.reshape(-1, 1)).ravel()
        
        best_score = -1.0
        best_w_if = self.w_isolation_forest
        
        for w_if in np.linspace(0.0, 1.0, n_grid):
            w_lof = 1.0 - w_if
            combined = w_if * scaled_if + w_lof * scaled_lof
            preds = (combined >= self.default_threshold).astype(int)
            
            if metric == "f1":
                score = f1_score(y_val, preds, zero_division=0)
            elif metric == "precision":
                score = precision_score(y_val, preds, zero_division=0)
            elif metric == "recall":
                score = recall_score(y_val, preds, zero_division=0)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            if score > best_score:
                best_score = score
                best_w_if = w_if
        
        self.w_isolation_forest = best_w_if
        self.w_lof = 1.0 - best_w_if
        
        logger.info(
            "Weight calibration: best_%s=%.4f, w_if=%.3f, w_lof=%.3f",
            metric, best_score, self.w_isolation_forest, self.w_lof
        )
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return calibrated anomaly probabilities in [0, 1].
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features).
            
        Returns
        -------
        np.ndarray
            Anomaly probabilities in [0, 1].
        """
        self._check_fitted()
        
        raw_if = -self.isolation_forest_.score_samples(X)
        scaled_if = self._if_scaler.transform(raw_if.reshape(-1, 1)).ravel()
        
        raw_lof = -self.lof_.score_samples(X)
        scaled_lof = self._lof_scaler.transform(raw_lof.reshape(-1, 1)).ravel()
        
        combined = self.w_isolation_forest * scaled_if + self.w_lof * scaled_lof
        return combined.clip(0.0, 1.0)
    
    def predict(
        self,
        X: np.ndarray,
        threshold: float | None = None,
    ) -> np.ndarray:
        """
        Return binary anomaly labels (1 = anomaly, 0 = normal).
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features).
        threshold : float | None
            Decision threshold. Uses default_threshold if None.
            
        Returns
        -------
        np.ndarray
            Binary labels (0 or 1).
        """
        thr = threshold if threshold is not None else self.default_threshold
        proba = self.predict_proba(X)
        return (proba >= thr).astype(int)
    
    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores in [0, 1]. Alias for predict_proba()."""
        return self.predict_proba(X)
    
    def explain(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
        top_k: int = 5,
        n_shap_samples: int = 200,
    ) -> list[dict]:
        """
        Generate per-sample anomaly explanations.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features).
        feature_names : list[str] | None
            Feature names.
        top_k : int
            Number of top contributing features.
        n_shap_samples : int
            Samples for feature importance computation.
            
        Returns
        -------
        list[dict]
            Per-sample explanation dicts.
        """
        self._check_fitted()
        
        names = feature_names or self.feature_names_ or [
            f"feature_{i}" for i in range(X.shape[1])
        ]
        
        if_scores = self.isolation_forest_.score_samples(X)
        lof_scores = self.lof_.score_samples(X)
        
        # Normalize scores
        if_norm = (-if_scores).clip(0, 1)
        lof_norm = (-lof_scores).clip(0, 1)
        
        ensemble = self.w_isolation_forest * if_norm + self.w_lof * lof_norm
        calibrated = self._score_scaler.transform(ensemble.reshape(-1, 1))
        proba = calibrated.ravel().clip(0.0, 1.0)
        labels = (proba >= self.default_threshold).astype(int)
        
        # Feature importance from Isolation Forest
        importance = self._get_feature_importance(X, names)
        top_features = list(importance.keys())[:top_k]
        
        explanations = []
        for i in range(len(X)):
            top_feats = [
                {
                    "feature": fname,
                    "importance": round(importance[fname], 6),
                    "value": round(float(X[i, names.index(fname)]), 6),
                    "direction": "high" if X[i, names.index(fname)] > 0 else "low",
                }
                for fname in top_features
                if fname in names
            ]
            
            explanations.append({
                "sample_index": i,
                "ensemble_score": round(float(proba[i]), 6),
                "is_anomaly": bool(labels[i]),
                "if_score": round(float(if_norm[i]), 6),
                "lof_score": round(float(lof_norm[i]), 6),
                "top_features": top_feats,
            })
        
        return explanations
    
    def _raw_if_scores(self, X: np.ndarray) -> np.ndarray:
        """Return raw IsolationForest scores normalized to [0, 1]."""
        raw = self.isolation_forest_.score_samples(X)
        return (-raw).clip(0, 1)
    
    def _raw_lof_scores(self, X: np.ndarray) -> np.ndarray:
        """Return raw LOF scores normalized to [0, 1]."""
        raw = self.lof_.score_samples(X)
        return (-raw).clip(0, 1)
    
    def _get_feature_importance(
        self,
        X: np.ndarray,
        names: list[str],
    ) -> dict[str, float]:
        """Compute feature importance using Isolation Forest tree structure."""
        n_features = X.shape[1]
        feature_use = np.zeros(n_features)
        
        for tree in self.isolation_forest_.estimators_:
            tree_feat = tree.tree_.feature
            for feat_idx in tree_feat:
                if feat_idx >= 0:
                    feature_use[feat_idx] += 1
        
        total = feature_use.sum() or 1.0
        importances = (feature_use / total).tolist()
        
        result = dict(zip(names, importances))
        return dict(sorted(result.items(), key=lambda kv: kv[1], reverse=True))
    
    def _check_fitted(self) -> None:
        """Raise RuntimeError if not fitted."""
        if self.isolation_forest_ is None or self.lof_ is None:
            raise RuntimeError("Detector not fitted. Call fit() first.")
    
    def save(self, directory: str | Path) -> None:
        """Save the ensemble to a directory."""
        self._check_fitted()
        dirpath = Path(directory)
        dirpath.mkdir(parents=True, exist_ok=True)
        
        # Save sub-detectors
        joblib.dump(self.isolation_forest_, dirpath / "isolation_forest.pkl")
        joblib.dump(self.lof_, dirpath / "lof.pkl")
        joblib.dump(self._if_scaler, dirpath / "if_scaler.pkl")
        joblib.dump(self._lof_scaler, dirpath / "lof_scaler.pkl")
        
        # Save metadata
        meta = {
            "w_isolation_forest": self.w_isolation_forest,
            "w_lof": self.w_lof,
            "default_threshold": self.default_threshold,
            "feature_names": self.feature_names_,
            "calibration_history": self.calibration_history_,
        }
        with open(dirpath / "ensemble_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        
        logger.info("Ensemble saved to %s", dirpath)
    
    @classmethod
    def load(cls, directory: str | Path) -> "HybridAnomalyDetector":
        """Load an ensemble from a directory."""
        dirpath = Path(directory)
        
        with open(dirpath / "ensemble_meta.json") as f:
            meta = json.load(f)
        
        obj = cls(
            w_isolation_forest=meta["w_isolation_forest"],
            w_lof=meta["w_lof"],
            default_threshold=meta["default_threshold"],
        )
        obj.feature_names_ = meta.get("feature_names")
        obj.calibration_history_ = meta.get("calibration_history", [])
        
        obj.isolation_forest_ = joblib.load(dirpath / "isolation_forest.pkl")
        obj.lof_ = joblib.load(dirpath / "lof.pkl")
        obj._if_scaler = joblib.load(dirpath / "if_scaler.pkl")
        obj._lof_scaler = joblib.load(dirpath / "lof_scaler.pkl")
        
        logger.info("Ensemble loaded from %s", dirpath)
        return obj
    
    def __repr__(self) -> str:
        return (
            f"HybridAnomalyDetector("
            f"w_if={self.w_isolation_forest:.2f}, "
            f"w_lof={self.w_lof:.2f}, "
            f"threshold={self.default_threshold})"
        )
