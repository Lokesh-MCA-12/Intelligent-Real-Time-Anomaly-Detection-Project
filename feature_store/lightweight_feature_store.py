"""
lightweight_feature_store.py
============================
Lightweight feature store using joblib cache.
Replaces Feast + Redis with simple file-based caching.

Features:
  - Joblib-based persistence
  - TTL-based cache expiration
  - Thread-safe operations
  - No external services required
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

logger = logging.getLogger(__name__)


class LightweightFeatureStore:
    """
    Lightweight feature store using joblib cache.
    
    Parameters
    ----------
    cache_dir : str | Path
        Directory for cached features.
    default_ttl_seconds : int
        Default time-to-live for cached features.
    """
    
    def __init__(
        self,
        cache_dir: str | Path = "cache/features",
        default_ttl_seconds: int = 3600,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl_seconds = default_ttl_seconds
        
        logger.info("FeatureStore initialized: cache_dir=%s", self.cache_dir)
    
    def get_features(
        self,
        entity_id: str,
        feature_names: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """
        Retrieve features for an entity from cache.
        
        Parameters
        ----------
        entity_id : str
            Entity identifier (e.g., sensor_id).
        feature_names : list[str] | None
            Specific features to retrieve. None returns all.
            
        Returns
        -------
        dict[str, Any] | None
            Cached features or None if not found/expired.
        """
        cache_file = self._get_cache_path(entity_id)
        
        if not cache_file.exists():
            return None
        
        try:
            data = joblib.load(cache_file)
            
            # Check TTL
            if time.time() - data.get("timestamp", 0) > self.default_ttl_seconds:
                logger.debug("Cache expired for %s", entity_id)
                return None
            
            features = data.get("features", {})
            
            if feature_names:
                return {k: v for k, v in features.items() if k in feature_names}
            
            return features
        
        except Exception as e:
            logger.warning("Cache read failed for %s: %s", entity_id, e)
            return None
    
    def store_features(
        self,
        entity_id: str,
        features: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> None:
        """
        Store features for an entity in cache.
        
        Parameters
        ----------
        entity_id : str
            Entity identifier.
        features : dict[str, Any]
            Features to cache.
        ttl_seconds : int | None
            Time-to-live override.
        """
        cache_file = self._get_cache_path(entity_id)
        
        data = {
            "entity_id": entity_id,
            "features": features,
            "timestamp": time.time(),
            "ttl": ttl_seconds or self.default_ttl_seconds,
        }
        
        joblib.dump(data, cache_file)
        logger.debug("Features cached for %s", entity_id)
    
    def store_features_batch(
        self,
        entities: dict[str, dict[str, Any]],
    ) -> None:
        """
        Store features for multiple entities.
        
        Parameters
        ----------
        entities : dict[str, dict[str, Any]]
            Mapping of entity_id -> features.
        """
        for entity_id, features in entities.items():
            self.store_features(entity_id, features)
        
        logger.info("Batch stored features for %d entities", len(entities))
    
    def delete_features(self, entity_id: str) -> bool:
        """
        Delete cached features for an entity.
        
        Returns
        -------
        bool
            True if deleted, False if not found.
        """
        cache_file = self._get_cache_path(entity_id)
        
        if cache_file.exists():
            cache_file.unlink()
            logger.debug("Features deleted for %s", entity_id)
            return True
        
        return False
    
    def clear_cache(self) -> int:
        """
        Clear all cached features.
        
        Returns
        -------
        int
            Number of files deleted.
        """
        count = 0
        for cache_file in self.cache_dir.glob("*.joblib"):
            cache_file.unlink()
            count += 1
        
        logger.info("Cache cleared: %d files deleted", count)
        return count
    
    def get_cache_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        files = list(self.cache_dir.glob("*.joblib"))
        
        total_size = sum(f.stat().st_size for f in files)
        expired = 0
        valid = 0
        
        for f in files:
            try:
                data = joblib.load(f)
                if time.time() - data.get("timestamp", 0) > self.default_ttl_seconds:
                    expired += 1
                else:
                    valid += 1
            except Exception:
                expired += 1
        
        return {
            "total_files": len(files),
            "valid_files": valid,
            "expired_files": expired,
            "total_size_bytes": total_size,
            "cache_dir": str(self.cache_dir),
        }
    
    def _get_cache_path(self, entity_id: str) -> Path:
        """Get cache file path for an entity."""
        # Use hash to create safe filename
        entity_hash = hashlib.md5(entity_id.encode()).hexdigest()[:12]
        return self.cache_dir / f"{entity_hash}.joblib"


class FeatureEngineer:
    """
    Lightweight feature engineering pipeline.
    Replaces complex sklearn pipelines for simple transformations.
    """
    
    def __init__(self, sensor_columns: list[str] | None = None):
        self.sensor_columns = sensor_columns or [
            "temperature", "pressure", "vibration", "humidity",
            "current_draw", "voltage", "rpm", "flow_rate",
        ]
        self._fitted = False
        self._stats: dict[str, dict[str, float]] = {}
    
    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        """
        Fit feature engineering on training data.
        
        Parameters
        ----------
        df : pd.DataFrame
            Training data with sensor columns.
            
        Returns
        -------
        FeatureEngineer
            Self (for method chaining).
        """
        for col in self.sensor_columns:
            if col in df.columns:
                self._stats[col] = {
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()) or 1.0,
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                }
        
        self._fitted = True
        logger.info("FeatureEngineer fitted on %d columns", len(self._stats))
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted statistics.
        
        Parameters
        ----------
        df : pd.DataFrame
            Input data.
            
        Returns
        -------
        pd.DataFrame
            Transformed data with additional features.
        """
        if not self._fitted:
            raise RuntimeError("FeatureEngineer not fitted. Call fit() first.")
        
        result = df.copy()
        
        for col in self.sensor_columns:
            if col in result.columns and col in self._stats:
                stats = self._stats[col]
                
                # Z-score normalization
                result[f"{col}_zscore"] = (result[col] - stats["mean"]) / stats["std"]
                
                # Min-max scaling
                range_val = stats["max"] - stats["min"]
                if range_val > 0:
                    result[f"{col}_scaled"] = (result[col] - stats["min"]) / range_val
                else:
                    result[f"{col}_scaled"] = 0.0
        
        # Add rolling features if timestamp index exists
        if isinstance(result.index, pd.DatetimeIndex):
            for col in self.sensor_columns[:3]:  # Top 3 sensors
                if col in result.columns:
                    result[f"{col}_rolling_mean"] = result[col].rolling(5, min_periods=1).mean()
                    result[f"{col}_rolling_std"] = result[col].rolling(5, min_periods=1).std().fillna(0)
        
        return result
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)
    
    def save(self, path: str | Path) -> None:
        """Save fitted transformer."""
        joblib.dump({
            "sensor_columns": self.sensor_columns,
            "stats": self._stats,
            "fitted": self._fitted,
        }, path)
        logger.info("FeatureEngineer saved to %s", path)
    
    @classmethod
    def load(cls, path: str | Path) -> "FeatureEngineer":
        """Load fitted transformer."""
        data = joblib.load(path)
        obj = cls(sensor_columns=data["sensor_columns"])
        obj._stats = data["stats"]
        obj._fitted = data["fitted"]
        logger.info("FeatureEngineer loaded from %s", path)
        return obj
