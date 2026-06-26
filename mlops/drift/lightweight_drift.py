"""
lightweight_drift.py
====================
Lightweight data drift detection replacing Evidently.
Uses scipy.stats for statistical tests.

Features:
  - Population Stability Index (PSI)
  - Kolmogorov-Smirnov test
  - Simple threshold-based detection
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class DriftDetector:
    """
    Lightweight drift detector using statistical tests.
    
    Parameters
    ----------
    threshold : float
        PSI threshold above which drift is detected.
    """
    
    def __init__(self, threshold: float = 0.2):
        self.threshold = threshold
        self._reference_data: pd.DataFrame | None = None
    
    def set_reference(self, df: pd.DataFrame) -> None:
        """Set reference dataset for comparison."""
        self._reference_data = df.copy()
        logger.info("Reference data set: %d rows", len(df))
    
    def compute_psi(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """
        Compute Population Stability Index.
        
        PSI < 0.1  → no drift
        PSI < 0.25 → moderate drift
        PSI ≥ 0.25 → significant drift
        
        Parameters
        ----------
        reference : np.ndarray
            Reference distribution.
        current : np.ndarray
            Current distribution.
        n_bins : int
            Number of bins for histogram.
            
        Returns
        -------
        float
            PSI value.
        """
        # Remove NaN values
        reference = reference[~np.isnan(reference)]
        current = current[~np.isnan(current)]
        
        if len(reference) < 10 or len(current) < 10:
            return 0.0
        
        # Create bins from reference
        bins = np.histogram_bin_edges(reference, bins=n_bins)
        
        # Compute histograms
        ref_hist, _ = np.histogram(reference, bins=bins)
        cur_hist, _ = np.histogram(current, bins=bins)
        
        # Convert to proportions
        ref_pct = (ref_hist + 1e-6) / ref_hist.sum()
        cur_pct = (cur_hist + 1e-6) / cur_hist.sum()
        
        # PSI formula
        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        return psi
    
    def compute_ks_test(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> dict[str, float]:
        """
        Compute Kolmogorov-Smirnov test.
        
        Parameters
        ----------
        reference : np.ndarray
            Reference distribution.
        current : np.ndarray
            Current distribution.
            
        Returns
        -------
        dict
            KS statistic and p-value.
        """
        reference = reference[~np.isnan(reference)]
        current = current[~np.isnan(current)]
        
        if len(reference) < 10 or len(current) < 10:
            return {"statistic": 0.0, "pvalue": 1.0}
        
        statistic, pvalue = stats.ks_2samp(reference, current)
        return {
            "statistic": float(statistic),
            "pvalue": float(pvalue),
        }
    
    def check_drift(
        self,
        current_df: pd.DataFrame,
        numeric_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Check for data drift in current data.
        
        Parameters
        ----------
        current_df : pd.DataFrame
            Current data to check.
        numeric_columns : list[str] | None
            Columns to check. None uses all numeric columns.
            
        Returns
        -------
        dict
            Drift detection results.
        """
        if self._reference_data is None:
            logger.warning("No reference data set - using current data as reference")
            self.set_reference(current_df)
            return {
                "drift_detected": False,
                "psi_score": 0.0,
                "drifted_columns": [],
                "message": "Reference data initialized",
            }
        
        # Get numeric columns
        if numeric_columns is None:
            numeric_columns = [
                col for col in current_df.columns
                if col in self._reference_data.columns
                and current_df[col].dtype in ["float64", "int64", "float32", "int32"]
            ]
        
        psi_scores = {}
        ks_results = {}
        
        for col in numeric_columns:
            if col not in self._reference_data.columns:
                continue
            
            ref_vals = self._reference_data[col].dropna().values
            cur_vals = current_df[col].dropna().values
            
            if len(ref_vals) < 10 or len(cur_vals) < 10:
                continue
            
            # PSI
            psi = self.compute_psi(ref_vals, cur_vals)
            psi_scores[col] = psi
            
            # KS test
            ks = self.compute_ks_test(ref_vals, cur_vals)
            ks_results[col] = ks
        
        # Determine drift
        drifted_columns = [col for col, psi in psi_scores.items() if psi > self.threshold]
        mean_psi = np.mean(list(psi_scores.values())) if psi_scores else 0.0
        drift_detected = bool(drifted_columns) or mean_psi > self.threshold
        
        result = {
            "drift_detected": drift_detected,
            "psi_score": round(float(mean_psi), 4),
            "drifted_columns": drifted_columns,
            "psi_by_column": {k: round(v, 4) for k, v in psi_scores.items()},
            "ks_by_column": {
                k: {"statistic": round(v["statistic"], 4), "pvalue": round(v["pvalue"], 4)}
                for k, v in ks_results.items()
            },
            "reference_rows": len(self._reference_data),
            "current_rows": len(current_df),
            "threshold": self.threshold,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        
        logger.info(
            "Drift check: detected=%s, psi=%.4f, drifted_cols=%s",
            drift_detected, mean_psi, drifted_columns,
        )
        
        return result
    
    def save_state(self, path: str | Path) -> None:
        """Save detector state."""
        state = {
            "threshold": self.threshold,
            "reference_data": self._reference_data.to_dict() if self._reference_data is not None else None,
        }
        with open(path, "w") as f:
            json.dump(state, f, default=str)
        logger.info("Drift detector state saved to %s", path)
    
    def load_state(self, path: str | Path) -> None:
        """Load detector state."""
        with open(path) as f:
            state = json.load(f)
        
        self.threshold = state["threshold"]
        if state["reference_data"] is not None:
            self._reference_data = pd.DataFrame(state["reference_data"])
        logger.info("Drift detector state loaded from %s", path)


def check_drift():
    """Run drift check on available data."""
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("drift")
    
    detector = DriftDetector()
    
    # Try to load reference and current data
    data_file = Path("data/sensor_data.csv")
    if data_file.exists():
        df = pd.read_csv(data_file)
        
        # Split into reference (older) and current (newer)
        if len(df) > 1000:
            reference = df.iloc[:len(df)//2]
            current = df.iloc[len(df)//2:]
        else:
            reference = df
            current = df
        
        detector.set_reference(reference)
        result = detector.check_drift(current)
        
        logger.info("Drift check result: %s", result["drift_detected"])
        
        # Save result
        with open("data/drift_report.json", "w") as f:
            json.dump(result, f, indent=2, default=str)
        
        return result
    else:
        logger.info("No data file found - skipping drift check")
        return {"drift_detected": False, "message": "No data available"}


if __name__ == "__main__":
    check_drift()
