"""
lightweight_quality.py
======================
Lightweight data quality checks replacing Great Expectations.
Simple pandas-based validation with configurable rules.

Features:
  - Null rate checks
  - Range validation
  - Freshness checks
  - Row count validation
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


class DataQualityEngine:
    """
    Lightweight data quality engine.
    
    Parameters
    ----------
    data_dir : str | Path
        Directory containing data files.
    """
    
    def __init__(self, data_dir: str | Path = "data"):
        self.data_dir = Path(data_dir)
        self.results: list[dict[str, Any]] = []
    
    def check_null_rates(
        self,
        df: pd.DataFrame,
        critical_columns: list[str],
        threshold: float = 0.05,
    ) -> dict[str, Any]:
        """
        Check null rates in critical columns.
        
        Parameters
        ----------
        df : pd.DataFrame
            Data to check.
        critical_columns : list[str]
            Columns that must have low null rates.
        threshold : float
            Maximum acceptable null rate.
            
        Returns
        -------
        dict
            Check results.
        """
        total_rows = len(df)
        per_column = {}
        failed = []
        
        for col in critical_columns:
            if col not in df.columns:
                per_column[col] = 1.0
                failed.append(col)
                continue
            
            null_rate = df[col].isna().sum() / total_rows
            per_column[col] = round(float(null_rate), 6)
            
            if null_rate > threshold:
                failed.append(col)
        
        result = {
            "check": "null_rates",
            "passed": len(failed) == 0,
            "total_rows": total_rows,
            "threshold": threshold,
            "null_rates": per_column,
            "failed_columns": failed,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        
        self.results.append(result)
        return result
    
    def validate_ranges(
        self,
        df: pd.DataFrame,
        ranges: dict[str, tuple[float, float]],
        tolerance: float = 0.10,
    ) -> dict[str, Any]:
        """
        Validate sensor readings are within physical ranges.
        
        Parameters
        ----------
        df : pd.DataFrame
            Data to validate.
        ranges : dict[str, tuple[float, float]]
            Column name -> (min, max) valid range.
        tolerance : float
            Fraction of out-of-range values to allow.
            
        Returns
        -------
        dict
            Validation results.
        """
        total_rows = len(df)
        violations = {}
        total_violations = 0
        
        for col, (min_val, max_val) in ranges.items():
            if col not in df.columns:
                continue
            
            out_range = df[(df[col] < min_val) | (df[col] > max_val)]
            count = len(out_range)
            total_violations += count
            
            violations[col] = {
                "total": len(df[df[col].notna()]),
                "out_of_range": count,
                "rate": round(count / len(df), 4) if len(df) > 0 else 0,
                "range": [min_val, max_val],
            }
        
        violation_rate = total_violations / total_rows if total_rows > 0 else 0
        passed = violation_rate <= tolerance
        
        result = {
            "check": "range_validation",
            "passed": passed,
            "total_rows": total_rows,
            "total_violations": total_violations,
            "violation_rate": round(violation_rate, 4),
            "by_column": violations,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        
        self.results.append(result)
        return result
    
    def check_freshness(
        self,
        df: pd.DataFrame,
        timestamp_col: str = "timestamp",
        max_age_minutes: int = 10,
    ) -> dict[str, Any]:
        """
        Check data freshness.
        
        Parameters
        ----------
        df : pd.DataFrame
            Data to check.
        timestamp_col : str
            Column containing timestamps.
        max_age_minutes : int
            Maximum acceptable age in minutes.
            
        Returns
        -------
        dict
            Freshness check results.
        """
        if timestamp_col not in df.columns:
            return {
                "check": "freshness",
                "passed": False,
                "error": f"Column '{timestamp_col}' not found",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
        newest = df[timestamp_col].max()
        
        if pd.isnull(newest):
            return {
                "check": "freshness",
                "passed": False,
                "error": "All timestamps are null",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        
        now = pd.Timestamp.utcnow()
        age_minutes = (now - newest).total_seconds() / 60
        passed = age_minutes <= max_age_minutes
        
        result = {
            "check": "freshness",
            "passed": passed,
            "newest_record": newest.isoformat(),
            "age_minutes": round(age_minutes, 2),
            "threshold_minutes": max_age_minutes,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        
        self.results.append(result)
        return result
    
    def check_row_counts(
        self,
        df: pd.DataFrame,
        min_rows: int = 1000,
        window_minutes: int = 5,
    ) -> dict[str, Any]:
        """
        Check minimum row count.
        
        Parameters
        ----------
        df : pd.DataFrame
            Data to check.
        min_rows : int
            Minimum required rows.
        window_minutes : int
            Time window in minutes.
            
        Returns
        -------
        dict
            Row count check results.
        """
        actual = len(df)
        passed = actual >= min_rows
        
        result = {
            "check": "row_counts",
            "passed": passed,
            "actual_rows": actual,
            "expected_min": min_rows,
            "window_minutes": window_minutes,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        
        self.results.append(result)
        return result
    
    def run_all_checks(
        self,
        df: pd.DataFrame,
        critical_columns: list[str] | None = None,
        sensor_ranges: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, Any]:
        """
        Run all quality checks.
        
        Parameters
        ----------
        df : pd.DataFrame
            Data to check.
        critical_columns : list[str] | None
            Columns for null rate checks.
        sensor_ranges : dict[str, tuple[float, float]] | None
            Valid ranges for sensor columns.
            
        Returns
        -------
        dict
            Combined results.
        """
        self.results = []
        
        # Default critical columns
        if critical_columns is None:
            critical_columns = [
                "event_id", "sensor_id", "sensor_type", "value", "timestamp",
            ]
        
        # Default sensor ranges
        if sensor_ranges is None:
            sensor_ranges = {
                "temperature": (-50.0, 200.0),
                "pressure": (0.0, 10.0),
                "vibration": (0.0, 100.0),
            }
        
        # Run checks
        self.check_null_rates(df, critical_columns)
        self.validate_ranges(df, sensor_ranges)
        self.check_freshness(df)
        self.check_row_counts(df)
        
        # Aggregate results
        checks_passed = sum(1 for r in self.results if r["passed"])
        checks_failed = len(self.results) - checks_passed
        
        return {
            "overall_status": "PASS" if checks_failed == 0 else "FAIL",
            "checks_passed": checks_passed,
            "checks_failed": checks_failed,
            "results": self.results,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    
    def save_report(self, path: str | Path) -> None:
        """Save quality check results to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        
        logger.info("Quality report saved to %s", path)


def run_quality_checks():
    """Run quality checks on available data."""
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("quality")
    
    engine = DataQualityEngine()
    result = None
    
    # Try to load sensor data
    data_file = Path("data/sensor_data.csv")
    if data_file.exists():
        df = pd.read_csv(data_file)
        result = engine.run_all_checks(df)
        logger.info("Quality checks: %s", result["overall_status"])
        
        # Save report
        engine.save_report("data/quality_report.json")
    else:
        logger.info("No data file found - skipping quality checks")
    
    return result


if __name__ == "__main__":
    run_quality_checks()
