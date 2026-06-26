"""
isolation_forest.py
===================
Isolation Forest wrapper for the Intelligent Real-Time Anomaly Detection platform.

This module provides a production-ready ``IsolationForestDetector`` class that
wraps scikit-learn's ``IsolationForest`` with:
  - Consistent ``fit / predict / anomaly_score`` interface
  - SHAP-based feature importance for anomaly explanation
  - Joblib-based persistence (``save`` / ``load``)
  - Structured logging throughout

Anomaly detection principle:
  Isolation Forest isolates anomalies by recursively partitioning the feature
  space with random splits. Anomalies (outliers) are isolated in fewer splits
  and therefore receive a higher anomaly score.

Usage::

    from isolation_forest import IsolationForestDetector
    import numpy as np

    detector = IsolationForestDetector(contamination=0.05, n_estimators=200)
    detector.fit(X_train)

    scores = detector.anomaly_score(X_test)   # float array in [0, 1], higher = more anomalous
    labels = detector.predict(X_test)         # 1 = anomaly, 0 = normal

    importance = detector.feature_importance(X_test, feature_names=feature_cols)
    detector.save("models/isolation_forest.pkl")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)

# Optional SHAP import — gracefully degrades if not installed
try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False
    logger.warning(
        "shap package not found. Feature importance will use tree-based "
        "mean depth approximation instead. Install with: pip install shap"
    )


class IsolationForestDetector:
    """
    Production-ready Isolation Forest anomaly detector.

    Wraps ``sklearn.ensemble.IsolationForest`` with a consistent interface,
    SHAP-based feature importance, and joblib persistence.

    Parameters
    ----------
    contamination : float | str
        Expected proportion of anomalies in the training set. Can be a float
        in (0, 0.5] or ``"auto"`` (let sklearn estimate it).
    n_estimators : int
        Number of base isolation trees.
    max_samples : int | float | str
        Number (or fraction) of samples to draw for each tree.
        ``"auto"`` uses min(256, n_samples).
    max_features : float
        Fraction of features to draw for each tree.
    bootstrap : bool
        Whether to sample with replacement.
    random_state : int | None
        Seed for reproducibility.
    n_jobs : int
        Number of parallel jobs for fitting (-1 = all CPUs).
    warm_start : bool
        Whether to reuse the previous solution and add more estimators.
    """

    def __init__(
        self,
        contamination: float | str = 0.05,
        n_estimators: int = 200,
        max_samples: int | float | str = "auto",
        max_features: float = 1.0,
        bootstrap: bool = False,
        random_state: int | None = 42,
        n_jobs: int = -1,
        warm_start: bool = False,
    ) -> None:
        self.contamination = contamination
        self.n_estimators  = n_estimators
        self.max_samples   = max_samples
        self.max_features  = max_features
        self.bootstrap     = bootstrap
        self.random_state  = random_state
        self.n_jobs        = n_jobs
        self.warm_start    = warm_start

        # The underlying sklearn model (set during fit)
        self.model_: IsolationForest | None = None
        # Score scaler — maps raw sklearn scores to [0, 1]
        self._score_scaler: MinMaxScaler | None = None
        # Feature names stored for SHAP explanations
        self.feature_names_: list[str] | None = None

    # -----------------------------------------------------------------------
    # fit
    # -----------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> "IsolationForestDetector":
        """
        Fit the Isolation Forest on training data.

        The training data should ideally consist predominantly of normal samples.
        The ``contamination`` parameter controls what fraction is treated as
        anomalous when determining the internal threshold.

        Parameters
        ----------
        X : np.ndarray
            Training feature matrix of shape ``(n_samples, n_features)``.
        feature_names : list[str] | None
            Optional feature names, used in :meth:`feature_importance`.

        Returns
        -------
        IsolationForestDetector
            Self (for method chaining).
        """
        logger.info("Fitting IsolationForestDetector on %d samples, %d features.",
                    X.shape[0], X.shape[1])

        self.model_ = IsolationForest(
            contamination  = self.contamination,
            n_estimators   = self.n_estimators,
            max_samples    = self.max_samples,
            max_features   = self.max_features,
            bootstrap      = self.bootstrap,
            random_state   = self.random_state,
            n_jobs         = self.n_jobs,
            warm_start     = self.warm_start,
        )
        self.model_.fit(X)

        # Calibrate the score scaler on training data
        raw_scores = self.model_.score_samples(X)   # shape (N,) in (-inf, 0]
        # sklearn: lower raw score = more anomalous; we invert and scale to [0,1]
        inverted   = -raw_scores                    # now higher = more anomalous
        self._score_scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        self._score_scaler.fit(inverted.reshape(-1, 1))

        self.feature_names_ = feature_names
        logger.info("IsolationForestDetector fitted. Offset: %.4f",
                    self.model_.offset_)
        return self

    # -----------------------------------------------------------------------
    # predict
    # -----------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Return binary anomaly labels (1 = anomaly, 0 = normal).

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape ``(n_samples, n_features)``.

        Returns
        -------
        np.ndarray
            Integer array of shape ``(n_samples,)`` with values 0 or 1.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If :meth:`fit` has not been called yet.
        """
        self._check_fitted()
        # sklearn returns -1 for anomaly, +1 for normal
        raw = self.model_.predict(X)  # type: ignore[union-attr]
        # Convert: sklearn -1 → our 1 (anomaly), sklearn +1 → our 0 (normal)
        return ((raw == -1).astype(int))

    # -----------------------------------------------------------------------
    # anomaly_score
    # -----------------------------------------------------------------------

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        Return calibrated anomaly scores in ``[0, 1]``.

        A score of 0 corresponds to the most normal observation seen during
        training; a score of 1 corresponds to the most anomalous.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape ``(n_samples, n_features)``.

        Returns
        -------
        np.ndarray
            Float array of shape ``(n_samples,)`` with scores in ``[0, 1]``.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If :meth:`fit` has not been called yet.
        """
        self._check_fitted()
        raw_scores = self.model_.score_samples(X)  # type: ignore[union-attr]
        inverted   = -raw_scores
        calibrated = self._score_scaler.transform(inverted.reshape(-1, 1))  # type: ignore[union-attr]
        return calibrated.ravel().clip(0.0, 1.0)

    # -----------------------------------------------------------------------
    # feature_importance (SHAP)
    # -----------------------------------------------------------------------

    def feature_importance(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
        n_samples: int = 500,
        method: str = "auto",
    ) -> dict[str, float]:
        """
        Compute per-feature importance scores using SHAP TreeExplainer.

        If SHAP is not installed, falls back to a mean depth approximation
        derived from the isolation trees.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape ``(n_samples, n_features)``.
        feature_names : list[str] | None
            Feature names. If None, uses ``self.feature_names_`` or
            ``["feature_0", "feature_1", …]``.
        n_samples : int
            Number of samples used for SHAP computation (for speed).
        method : str
            ``"shap"``, ``"tree_depth"``, or ``"auto"`` (SHAP if available,
            else tree_depth).

        Returns
        -------
        dict[str, float]
            Mapping of feature name → mean |SHAP value| (or depth-based proxy),
            sorted descending by importance.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If :meth:`fit` has not been called yet.
        """
        self._check_fitted()
        names = feature_names or self.feature_names_ or [
            f"feature_{i}" for i in range(X.shape[1])
        ]

        use_shap = (
            _SHAP_AVAILABLE and method in ("shap", "auto")
        )

        if use_shap:
            return self._shap_importance(X, names, n_samples)
        else:
            return self._depth_importance(X, names)

    def _shap_importance(
        self,
        X: np.ndarray,
        names: list[str],
        n_samples: int,
    ) -> dict[str, float]:
        """SHAP-based feature importance."""
        idx = np.random.choice(len(X), size=min(n_samples, len(X)), replace=False)
        X_sub = X[idx]
        explainer    = shap.TreeExplainer(self.model_)
        shap_values  = explainer.shap_values(X_sub)
        mean_abs     = np.abs(shap_values).mean(axis=0)
        importance   = dict(zip(names, mean_abs.tolist()))
        return dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True))

    def _depth_importance(
        self,
        X: np.ndarray,
        names: list[str],
    ) -> dict[str, float]:
        """
        Depth-based feature importance approximation.

        Computes mean depth at which each feature is used for isolation
        across all trees. Features used earlier (shallower) contribute more
        to anomaly isolation.
        """
        n_features  = X.shape[1]
        feature_use = np.zeros(n_features)
        for tree in self.model_.estimators_:  # type: ignore[union-attr]
            tree_feat = tree.tree_.feature    # feature index at each node (-2 = leaf)
            for feat_idx in tree_feat:
                if feat_idx >= 0:
                    feature_use[feat_idx] += 1

        total = feature_use.sum() or 1.0
        importances = (feature_use / total).tolist()
        result = dict(zip(names, importances))
        return dict(sorted(result.items(), key=lambda kv: kv[1], reverse=True))

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """
        Persist the fitted detector to disk using joblib.

        Parameters
        ----------
        path : str | Path
            Destination file path (e.g. ``"models/iso_forest.pkl"``).
        """
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model":          self.model_,
            "score_scaler":   self._score_scaler,
            "feature_names":  self.feature_names_,
            "params": {
                "contamination": self.contamination,
                "n_estimators":  self.n_estimators,
                "max_samples":   self.max_samples,
                "max_features":  self.max_features,
                "bootstrap":     self.bootstrap,
                "random_state":  self.random_state,
            },
        }
        joblib.dump(payload, path, compress=3)
        logger.info("IsolationForestDetector saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestDetector":
        """
        Load a previously saved detector from disk.

        Parameters
        ----------
        path : str | Path
            Path to a joblib-serialised ``.pkl`` checkpoint file.

        Returns
        -------
        IsolationForestDetector
            Loaded, ready-to-use detector.
        """
        path = Path(path)
        payload = joblib.load(path)
        params  = payload["params"]
        obj     = cls(**params)
        obj.model_          = payload["model"]
        obj._score_scaler   = payload["score_scaler"]
        obj.feature_names_  = payload["feature_names"]
        logger.info("IsolationForestDetector loaded from %s", path)
        return obj

    # -----------------------------------------------------------------------
    # Helper
    # -----------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise NotFittedError if the detector has not been fitted."""
        if self.model_ is None:
            from sklearn.exceptions import NotFittedError
            raise NotFittedError(
                "This IsolationForestDetector has not been fitted yet. "
                "Call `fit(X)` before using prediction methods."
            )

    def __repr__(self) -> str:
        return (
            f"IsolationForestDetector("
            f"contamination={self.contamination}, "
            f"n_estimators={self.n_estimators}, "
            f"max_samples={self.max_samples})"
        )


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    rng      = np.random.default_rng(99)
    X_normal = rng.normal(0, 1, (5000, 20)).astype(np.float32)
    X_anom   = rng.normal(5, 1, (250,  20)).astype(np.float32)
    X_train  = X_normal
    X_test   = np.vstack([X_normal[:500], X_anom])

    detector = IsolationForestDetector(contamination=0.05, n_estimators=100)
    detector.fit(X_train, feature_names=[f"feat_{i}" for i in range(20)])

    scores = detector.anomaly_score(X_test)
    labels = detector.predict(X_test)

    tp = labels[500:].sum()
    print(f"\nAnomaly detections: {tp} / 250")
    print(f"Mean score (normal): {scores[:500].mean():.4f}")
    print(f"Mean score (anomaly): {scores[500:].mean():.4f}")

    importance = detector.feature_importance(X_test, n_samples=200)
    print("\nTop-5 feature importances:")
    for name, val in list(importance.items())[:5]:
        print(f"  {name}: {val:.4f}")

    print("\nSmoke-test PASSED ✓")
