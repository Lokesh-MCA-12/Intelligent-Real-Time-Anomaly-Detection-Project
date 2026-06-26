"""
lightweight_detector.py
=======================
Lightweight anomaly detector using only scikit-learn.
Replaces the PyTorch AutoEncoder with sklearn's LocalOutlierFactor.

Features:
  - IsolationForest + LocalOutlierFactor ensemble
  - No deep learning dependencies
  - Fast training and inference
  - Joblib persistence
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


class LightweightAnomalyDetector:
    """
    Lightweight ensemble anomaly detector using only scikit-learn.
    
    Combines IsolationForest and LocalOutlierFactor for robust detection.
    No PyTorch or deep learning required.
    
    Parameters
    ----------
    contamination : float
        Expected proportion of anomalies.
    n_estimators : int
        Number of isolation trees.
    lof_n_neighbors : int
        Number of neighbors for LOF.
    random_state : int | None
        Random seed for reproducibility.
    """
    
    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 200,
        lof_n_neighbors: int = 20,
        random_state: int | None = 42,
    ) -> None:
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.lof_n_neighbors = lof_n_neighbors
        self.random_state = random_state
        
        # Sub-detectors
        self.isolation_forest_: IsolationForest | None = None
        self.lof_: LocalOutlierFactor | None = None
        self._score_scaler: MinMaxScaler | None = None
        
        # Ensemble weights
        self.w_if = 0.6
        self.w_lof = 0.4
        self.default_threshold = 0.5
        
        # Feature names
        self.feature_names_: list[str] | None = None
        
        logger.info(
            "LightweightAnomalyDetector initialized: contamination=%.3f, n_estimators=%d",
            contamination, n_estimators
        )
    
    def fit(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> "LightweightAnomalyDetector":
        """
        Fit both sub-detectors on training data.
        
        Parameters
        ----------
        X : np.ndarray
            Training feature matrix of shape (n_samples, n_features).
        feature_names : list[str] | None
            Optional feature names for explanations.
            
        Returns
        -------
        LightweightAnomalyDetector
            Self (for method chaining).
        """
        logger.info("Fitting on %d samples, %d features", X.shape[0], X.shape[1])
        
        # Isolation Forest
        self.isolation_forest_ = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.isolation_forest_.fit(X)
        logger.info("IsolationForest fitted")
        
        # Local Outlier Factor (novelty detection mode)
        self.lof_ = LocalOutlierFactor(
            n_neighbors=min(self.lof_n_neighbors, len(X) - 1),
            contamination=self.contamination,
            novelty=True,
        )
        self.lof_.fit(X)
        logger.info("LocalOutlierFactor fitted")
        
        # Calibrate score scaler on training data
        if_scores = self._raw_if_scores(X)
        lof_scores = self._raw_lof_scores(X)
        
        combined = self.w_if * if_scores + self.w_lof * lof_scores
        self._score_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        self._score_scaler.fit(combined.reshape(-1, 1))
        
        self.feature_names_ = feature_names
        logger.info("Score scaler calibrated")
        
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
        
        if_scores = self._raw_if_scores(X)
        lof_scores = self._raw_lof_scores(X)
        
        combined = self.w_if * if_scores + self.w_lof * lof_scores
        calibrated = self._score_scaler.transform(combined.reshape(-1, 1))
        
        return calibrated.ravel().clip(0.0, 1.0)
    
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
        """
        Return anomaly scores in [0, 1].
        
        Alias for predict_proba() for backward compatibility.
        """
        return self.predict_proba(X)
    
    def explain(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Generate per-sample anomaly explanations.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features).
        feature_names : list[str] | None
            Feature names. Falls back to self.feature_names_.
        top_k : int
            Number of top contributing features.
            
        Returns
        -------
        list[dict]
            Per-sample explanation dicts.
        """
        self._check_fitted()
        
        names = feature_names or self.feature_names_ or [
            f"feature_{i}" for i in range(X.shape[1])
        ]
        
        proba = self.predict_proba(X)
        labels = self.predict(X)
        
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
                "anomaly_score": round(float(proba[i]), 6),
                "is_anomaly": bool(labels[i]),
                "confidence": round(float(abs(proba[i] - 0.5) * 2.0), 6),
                "top_features": top_feats,
            })
        
        return explanations
    
    def _raw_if_scores(self, X: np.ndarray) -> np.ndarray:
        """Return raw IsolationForest anomaly scores."""
        raw = self.isolation_forest_.score_samples(X)
        return -raw  # Invert so higher = more anomalous
    
    def _raw_lof_scores(self, X: np.ndarray) -> np.ndarray:
        """Return raw LOF anomaly scores."""
        raw = self.lof_.score_samples(X)
        return -raw  # Invert so higher = more anomalous
    
    def _get_feature_importance(
        self,
        X: np.ndarray,
        names: list[str],
    ) -> dict[str, float]:
        """
        Compute feature importance using Isolation Forest tree structure.
        
        Features used earlier (shallower) contribute more to anomaly isolation.
        """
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
        """
        Save the detector to a directory.
        
        Parameters
        ----------
        directory : str | Path
            Target directory path.
        """
        self._check_fitted()
        dirpath = Path(directory)
        dirpath.mkdir(parents=True, exist_ok=True)
        
        # Save sub-detectors
        joblib.dump(self.isolation_forest_, dirpath / "isolation_forest.pkl")
        joblib.dump(self.lof_, dirpath / "lof.pkl")
        joblib.dump(self._score_scaler, dirpath / "score_scaler.pkl")
        
        # Save metadata
        import json
        meta = {
            "contamination": self.contamination,
            "n_estimators": self.n_estimators,
            "lof_n_neighbors": self.lof_n_neighbors,
            "w_if": self.w_if,
            "w_lof": self.w_lof,
            "default_threshold": self.default_threshold,
            "feature_names": self.feature_names_,
        }
        with open(dirpath / "detector_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        
        logger.info("Detector saved to %s", dirpath)
    
    @classmethod
    def load(cls, directory: str | Path) -> "LightweightAnomalyDetector":
        """
        Load a saved detector from a directory.
        
        Parameters
        ----------
        directory : str | Path
            Directory containing saved model files.
            
        Returns
        -------
        LightweightAnomalyDetector
            Loaded detector.
        """
        import json
        dirpath = Path(directory)
        
        # Load metadata
        with open(dirpath / "detector_meta.json") as f:
            meta = json.load(f)
        
        obj = cls(
            contamination=meta["contamination"],
            n_estimators=meta["n_estimators"],
            lof_n_neighbors=meta["lof_n_neighbors"],
        )
        obj.w_if = meta["w_if"]
        obj.w_lof = meta["w_lof"]
        obj.default_threshold = meta["default_threshold"]
        obj.feature_names_ = meta.get("feature_names")
        
        # Load sub-detectors
        obj.isolation_forest_ = joblib.load(dirpath / "isolation_forest.pkl")
        obj.lof_ = joblib.load(dirpath / "lof.pkl")
        obj._score_scaler = joblib.load(dirpath / "score_scaler.pkl")
        
        logger.info("Detector loaded from %s", dirpath)
        return obj
    
    def __repr__(self) -> str:
        return (
            f"LightweightAnomalyDetector("
            f"contamination={self.contamination}, "
            f"w_if={self.w_if:.2f}, "
            f"w_lof={self.w_lof:.2f})"
        )
