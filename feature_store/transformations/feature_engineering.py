"""
feature_engineering.py
=======================
Comprehensive, sklearn-compatible feature engineering pipeline for the
Intelligent Real-Time Anomaly Detection platform.

The pipeline computes:
  1. Rolling statistics  (mean, std, min, max)  with windows: 1min, 5min, 15min
  2. Lag features        (t-1, t-5, t-15)
  3. Rate-of-change      (first-order discrete derivative)
  4. Z-score normalisation (robust to outliers via median / IQR)
  5. Fourier features    for seasonality / cyclical pattern detection
  6. Cross-sensor correlation features (pairwise Pearson over rolling window)

All transformers are sklearn ``BaseEstimator`` / ``TransformerMixin`` subclasses
so they can be composed into a standard ``Pipeline`` or ``ColumnTransformer``.

Usage example::

    from feature_engineering import build_feature_pipeline
    import pandas as pd

    df = pd.read_csv("data/sample_iot_data.csv", parse_dates=["timestamp"])
    df = df.sort_values("timestamp").set_index("timestamp")

    pipeline = build_feature_pipeline(sensor_columns=["temperature", "pressure"])
    X_transformed = pipeline.fit_transform(df)
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

warnings.filterwarnings("ignore", category=FutureWarning)

# Sensor columns used across the platform
DEFAULT_SENSOR_COLS: list[str] = [
    "temperature",
    "pressure",
    "vibration",
    "humidity",
    "current_draw",
    "voltage",
    "rpm",
    "flow_rate",
]

# Rolling window sizes mapped to their string representation (pandas offset alias)
ROLLING_WINDOWS: dict[str, str] = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
}


# ---------------------------------------------------------------------------
# 1. Rolling Statistics Transformer
# ---------------------------------------------------------------------------


class RollingStatisticsTransformer(BaseEstimator, TransformerMixin):
    """
    Compute rolling-window statistics (mean, std, min, max) for numeric columns.

    For each column and each window size the transformer creates four new
    features, e.g. ``temperature_rolling_mean_5m``.

    Parameters
    ----------
    columns : list[str]
        Column names on which to compute rolling statistics.
    windows : dict[str, str]
        Mapping of window label → pandas offset alias, e.g.
        ``{"1m": "1min", "5m": "5min"}``.
    min_periods : int
        Minimum number of observations required for a valid result.
        Rows with fewer observations are filled forward then backward.
    """

    def __init__(
        self,
        columns: list[str] = DEFAULT_SENSOR_COLS,
        windows: dict[str, str] | None = None,
        min_periods: int = 1,
    ) -> None:
        self.columns = columns
        self.windows = windows or ROLLING_WINDOWS
        self.min_periods = min_periods

    def fit(self, X: pd.DataFrame, y: Any = None) -> "RollingStatisticsTransformer":
        """Fit is a no-op for stateless rolling transformers."""
        self._validate_columns(X)
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """
        Compute rolling statistics and append as new columns.

        Parameters
        ----------
        X : pd.DataFrame
            Input DataFrame with a DatetimeIndex (required for time-based
            rolling windows).

        Returns
        -------
        pd.DataFrame
            Input DataFrame with additional rolling-statistic columns appended.
        """
        self._validate_columns(X)
        result = X.copy()

        has_datetime_index = isinstance(X.index, pd.DatetimeIndex)

        for label, window in self.windows.items():
            for col in self.columns:
                if col not in X.columns:
                    continue
                win = (
                    X[col].rolling(window=window, min_periods=self.min_periods)
                    if has_datetime_index
                    else X[col].rolling(window=int(label.replace("m", "")), min_periods=self.min_periods)
                )
                result[f"{col}_rolling_mean_{label}"] = win.mean()
                result[f"{col}_rolling_std_{label}"]  = win.std()
                result[f"{col}_rolling_min_{label}"]  = win.min()
                result[f"{col}_rolling_max_{label}"]  = win.max()

        # Forward-fill then back-fill to handle NaNs at window boundaries
        result = result.ffill().bfill()
        return result

    def _validate_columns(self, X: pd.DataFrame) -> None:
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise ValueError(f"Columns not found in DataFrame: {missing}")


# ---------------------------------------------------------------------------
# 2. Lag Features Transformer
# ---------------------------------------------------------------------------


class LagFeaturesTransformer(BaseEstimator, TransformerMixin):
    """
    Create lag (shifted) copies of numeric columns.

    Lag features encode the historical value of a signal at t-k, which is
    essential for detecting slow drift anomalies.

    Parameters
    ----------
    columns : list[str]
        Columns to lag.
    lags : list[int]
        Lag steps, e.g. ``[1, 5, 15]`` creates t-1, t-5, t-15.
    """

    def __init__(
        self,
        columns: list[str] = DEFAULT_SENSOR_COLS,
        lags: list[int] | None = None,
    ) -> None:
        self.columns = columns
        self.lags = lags or [1, 5, 15]

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LagFeaturesTransformer":
        """Stateless — nothing to fit."""
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """
        Append lag columns to the DataFrame.

        Parameters
        ----------
        X : pd.DataFrame
            Input DataFrame.

        Returns
        -------
        pd.DataFrame
            Input DataFrame with lag columns appended.
        """
        result = X.copy()
        for col in self.columns:
            if col not in X.columns:
                continue
            for lag in self.lags:
                result[f"{col}_lag_{lag}"] = X[col].shift(lag)

        result = result.ffill().bfill()
        return result


# ---------------------------------------------------------------------------
# 3. Rate of Change Transformer
# ---------------------------------------------------------------------------


class RateOfChangeTransformer(BaseEstimator, TransformerMixin):
    """
    Compute first-order discrete derivatives (rate of change) for each column.

    The rate of change is:  ``delta_x = x[t] - x[t - period]``

    Optionally the percentage change can be computed instead.

    Parameters
    ----------
    columns : list[str]
        Columns for which to compute the derivative.
    periods : list[int]
        Number of steps over which to compute the difference.
    use_pct_change : bool
        If True, compute percentage change instead of absolute change.
    """

    def __init__(
        self,
        columns: list[str] = DEFAULT_SENSOR_COLS,
        periods: list[int] | None = None,
        use_pct_change: bool = False,
    ) -> None:
        self.columns = columns
        self.periods = periods or [1]
        self.use_pct_change = use_pct_change

    def fit(self, X: pd.DataFrame, y: Any = None) -> "RateOfChangeTransformer":
        """Stateless — nothing to fit."""
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """
        Append rate-of-change columns.

        Parameters
        ----------
        X : pd.DataFrame
            Input DataFrame.

        Returns
        -------
        pd.DataFrame
            Input with rate-of-change columns appended.
        """
        result = X.copy()
        for col in self.columns:
            if col not in X.columns:
                continue
            for period in self.periods:
                suffix = f"_roc_{period}"
                if self.use_pct_change:
                    result[f"{col}{suffix}"] = X[col].pct_change(periods=period)
                else:
                    result[f"{col}{suffix}"] = X[col].diff(periods=period)

        result = result.ffill().bfill()
        return result


# ---------------------------------------------------------------------------
# 4. Z-Score Normalisation Transformer
# ---------------------------------------------------------------------------


class ZScoreTransformer(BaseEstimator, TransformerMixin):
    """
    Compute online Z-scores for numeric columns.

    Two modes are available:
    - **global**:  fit once on training data, apply globally (standard sklearn approach).
    - **rolling**: compute Z-score within a rolling window (useful for non-stationary signals).

    Parameters
    ----------
    columns : list[str]
        Columns to normalise.
    mode : str
        ``"global"`` or ``"rolling"``.
    rolling_window : str | int
        Rolling window for ``"rolling"`` mode. Can be a pandas offset string
        (e.g. ``"15min"``) or an integer number of steps.
    robust : bool
        If True, use median and IQR instead of mean and std for robustness.
    """

    def __init__(
        self,
        columns: list[str] = DEFAULT_SENSOR_COLS,
        mode: str = "global",
        rolling_window: str | int = "15min",
        robust: bool = True,
    ) -> None:
        self.columns = columns
        self.mode = mode
        self.rolling_window = rolling_window
        self.robust = robust

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ZScoreTransformer":
        """
        Compute and store global mean/std (or median/IQR) for each column.

        Parameters
        ----------
        X : pd.DataFrame
            Training data.

        Returns
        -------
        ZScoreTransformer
            Fitted transformer.
        """
        if self.mode == "global":
            self.centers_: dict[str, float] = {}
            self.scales_: dict[str, float] = {}
            for col in self.columns:
                if col not in X.columns:
                    continue
                if self.robust:
                    self.centers_[col] = float(X[col].median())
                    q75, q25 = np.percentile(X[col].dropna(), [75, 25])
                    iqr = q75 - q25
                    self.scales_[col] = float(iqr) if iqr > 0 else 1.0
                else:
                    self.centers_[col] = float(X[col].mean())
                    self.scales_[col]  = float(X[col].std()) or 1.0
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """
        Apply Z-score normalisation and append ``_zscore`` columns.

        Parameters
        ----------
        X : pd.DataFrame
            Input DataFrame.

        Returns
        -------
        pd.DataFrame
            Input with ``_zscore`` columns appended.
        """
        result = X.copy()

        if self.mode == "global":
            check_is_fitted(self, ["centers_", "scales_"])
            for col in self.columns:
                if col not in X.columns:
                    continue
                center = self.centers_.get(col, 0.0)
                scale  = self.scales_.get(col, 1.0)
                result[f"{col}_zscore"] = (X[col] - center) / scale

        elif self.mode == "rolling":
            has_datetime_index = isinstance(X.index, pd.DatetimeIndex)
            for col in self.columns:
                if col not in X.columns:
                    continue
                win_kw = {"window": self.rolling_window, "min_periods": 1}
                if not has_datetime_index:
                    win_kw["window"] = (
                        int(self.rolling_window.replace("min", "").replace("m", ""))
                        if isinstance(self.rolling_window, str)
                        else self.rolling_window
                    )
                rolling = X[col].rolling(**win_kw)
                r_mean = rolling.mean()
                r_std  = rolling.std().replace(0, 1.0)
                result[f"{col}_zscore"] = (X[col] - r_mean) / r_std
        else:
            raise ValueError(f"Unknown mode '{self.mode}'. Choose 'global' or 'rolling'.")

        result = result.ffill().bfill()
        return result


# ---------------------------------------------------------------------------
# 5. Fourier Features Transformer (seasonality detection)
# ---------------------------------------------------------------------------


class FourierFeaturesTransformer(BaseEstimator, TransformerMixin):
    """
    Add Fourier (sine / cosine) features to capture cyclical seasonality.

    For each period P and each harmonic k the following pair is added::

        sin(2π·k·t / P),  cos(2π·k·t / P)

    These features allow linear and non-linear models to learn periodic patterns
    such as daily machine usage cycles, weekly demand patterns, etc.

    Parameters
    ----------
    periods : list[float]
        Seasonality periods expressed in number of samples (or seconds if the
        index is a DatetimeIndex).  E.g. 1440 samples/day at 1-min frequency.
    n_harmonics : int
        Number of Fourier harmonics per period.
    time_col : str | None
        If given, use this column as the time axis; otherwise use the integer
        row index.
    """

    def __init__(
        self,
        periods: list[float] | None = None,
        n_harmonics: int = 3,
        time_col: str | None = None,
    ) -> None:
        self.periods    = periods or [1440.0, 10080.0]  # daily & weekly at 1-min freq
        self.n_harmonics = n_harmonics
        self.time_col   = time_col

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FourierFeaturesTransformer":
        """Stateless — nothing to fit."""
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """
        Append sine/cosine Fourier feature columns.

        Parameters
        ----------
        X : pd.DataFrame
            Input DataFrame.

        Returns
        -------
        pd.DataFrame
            Input with Fourier feature columns appended.
        """
        result = X.copy()

        if self.time_col and self.time_col in X.columns:
            t = X[self.time_col].astype(np.int64) / 1e9  # ns → seconds
        elif isinstance(X.index, pd.DatetimeIndex):
            t = X.index.astype(np.int64) / 1e9           # ns → seconds
        else:
            t = np.arange(len(X), dtype=np.float64)

        t = np.asarray(t, dtype=np.float64)

        for period in self.periods:
            for k in range(1, self.n_harmonics + 1):
                angle = 2.0 * np.pi * k * t / period
                result[f"fourier_sin_p{int(period)}_h{k}"] = np.sin(angle)
                result[f"fourier_cos_p{int(period)}_h{k}"] = np.cos(angle)

        return result


# ---------------------------------------------------------------------------
# 6. Cross-Sensor Correlation Transformer
# ---------------------------------------------------------------------------


class CrossSensorCorrelationTransformer(BaseEstimator, TransformerMixin):
    """
    Compute pairwise Pearson correlations between sensor columns within a
    rolling window.

    For each pair (A, B) a new feature ``corr_A_B_<window>`` is created.
    Abnormal cross-sensor correlations (e.g. temperature decoupled from
    current_draw) are strong anomaly signals.

    Parameters
    ----------
    columns : list[str]
        Sensor columns to correlate.
    window : str | int
        Rolling window size (pandas offset alias or integer steps).
    min_periods : int
        Minimum observations required for a valid correlation.
    pairs : list[tuple[str, str]] | None
        Explicit list of column pairs. If None, all combinations are used.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        window: str | int = "15min",
        min_periods: int = 5,
        pairs: list[tuple[str, str]] | None = None,
    ) -> None:
        self.columns     = columns or ["temperature", "pressure", "current_draw", "voltage"]
        self.window      = window
        self.min_periods = min_periods
        self.pairs       = pairs

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CrossSensorCorrelationTransformer":
        """Stateless — nothing to fit."""
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """
        Append pairwise rolling-correlation columns.

        Parameters
        ----------
        X : pd.DataFrame
            Input DataFrame.

        Returns
        -------
        pd.DataFrame
            Input with cross-sensor correlation columns appended.
        """
        result = X.copy()
        available_cols = [c for c in self.columns if c in X.columns]

        if self.pairs:
            pairs_to_use = [(a, b) for a, b in self.pairs if a in X.columns and b in X.columns]
        else:
            pairs_to_use = [
                (available_cols[i], available_cols[j])
                for i in range(len(available_cols))
                for j in range(i + 1, len(available_cols))
            ]

        has_datetime_index = isinstance(X.index, pd.DatetimeIndex)
        win_label = str(self.window).replace("min", "m")

        for col_a, col_b in pairs_to_use:
            win_kw: dict[str, Any] = {"min_periods": self.min_periods}
            if has_datetime_index and isinstance(self.window, str):
                win_kw["window"] = self.window
            else:
                win_kw["window"] = (
                    int(self.window.replace("min", "").replace("m", ""))
                    if isinstance(self.window, str)
                    else self.window
                )

            corr_series = (
                X[col_a]
                .rolling(**win_kw)
                .corr(X[col_b])
            )
            col_name = f"corr_{col_a}_{col_b}_{win_label}"
            result[col_name] = corr_series

        result = result.ffill().bfill()
        return result


# ---------------------------------------------------------------------------
# 7. Column Selector (utility for sklearn compatibility)
# ---------------------------------------------------------------------------


class ColumnSelector(BaseEstimator, TransformerMixin):
    """
    Select a subset of columns from a DataFrame.

    This is useful at the end of a pipeline to drop intermediate helper columns
    and return only the final feature set.

    Parameters
    ----------
    columns : list[str] | None
        Columns to keep. If None, all numeric columns are selected.
    drop_non_numeric : bool
        Whether to drop non-numeric columns from the output.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        drop_non_numeric: bool = True,
    ) -> None:
        self.columns = columns
        self.drop_non_numeric = drop_non_numeric

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ColumnSelector":
        """Record available numeric columns during fit."""
        if self.columns is None:
            self.selected_columns_: list[str] = list(X.select_dtypes(include="number").columns)
        else:
            self.selected_columns_ = [c for c in self.columns if c in X.columns]
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """Return only the selected (or all numeric) columns."""
        check_is_fitted(self, ["selected_columns_"])
        cols = [c for c in self.selected_columns_ if c in X.columns]
        out = X[cols]
        if self.drop_non_numeric:
            out = out.select_dtypes(include="number")
        return out


# ---------------------------------------------------------------------------
# 8. NaN Imputer for DataFrames
# ---------------------------------------------------------------------------


class DataFrameImputer(BaseEstimator, TransformerMixin):
    """
    Simple imputer that operates on pandas DataFrames (preserves column names).

    Parameters
    ----------
    strategy : str
        One of ``"mean"``, ``"median"``, ``"ffill"``, ``"bfill"``.
    fill_value : float | None
        Constant fill value; used only when strategy is ``"constant"``.
    """

    def __init__(
        self,
        strategy: str = "median",
        fill_value: float | None = None,
    ) -> None:
        self.strategy   = strategy
        self.fill_value = fill_value

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DataFrameImputer":
        """Compute per-column fill statistics during fit."""
        numeric = X.select_dtypes(include="number")
        if self.strategy == "mean":
            self.fill_values_: dict[str, float] = numeric.mean().to_dict()
        elif self.strategy == "median":
            self.fill_values_ = numeric.median().to_dict()
        elif self.strategy in ("ffill", "bfill", "constant"):
            self.fill_values_ = {}
        else:
            raise ValueError(f"Unknown strategy '{self.strategy}'.")
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        """Apply imputation."""
        result = X.copy()
        if self.strategy in ("mean", "median"):
            check_is_fitted(self, ["fill_values_"])
            result = result.fillna(self.fill_values_)
        elif self.strategy == "ffill":
            result = result.ffill().bfill()
        elif self.strategy == "bfill":
            result = result.bfill().ffill()
        elif self.strategy == "constant":
            result = result.fillna(self.fill_value if self.fill_value is not None else 0.0)
        # Final fallback to guarantee no NaNs remain (e.g. if a whole column is NaN and median is NaN)
        result = result.fillna(0.0)
        return result


# ---------------------------------------------------------------------------
# 9. Pipeline Factory
# ---------------------------------------------------------------------------


def build_feature_pipeline(
    sensor_columns: list[str] | None = None,
    rolling_windows: dict[str, str] | None = None,
    lag_steps: list[int] | None = None,
    roc_periods: list[int] | None = None,
    fourier_periods: list[float] | None = None,
    n_fourier_harmonics: int = 3,
    correlation_window: str = "15min",
    zscore_mode: str = "global",
    include_fourier: bool = True,
    include_cross_corr: bool = True,
) -> Pipeline:
    """
    Build and return the full sklearn-compatible feature engineering pipeline.

    The pipeline applies transformers sequentially in this order:

    1. DataFrameImputer         — fill NaN values with column medians
    2. RollingStatisticsTransformer — rolling mean/std/min/max
    3. LagFeaturesTransformer   — lag features (t-1, t-5, t-15)
    4. RateOfChangeTransformer  — first-order derivatives
    5. ZScoreTransformer        — Z-score normalisation
    6. FourierFeaturesTransformer (optional)
    7. CrossSensorCorrelationTransformer (optional)
    8. DataFrameImputer         — clean up any remaining NaNs
    9. ColumnSelector           — select all numeric output features

    Parameters
    ----------
    sensor_columns : list[str] | None
        Sensor column names to transform. Defaults to ``DEFAULT_SENSOR_COLS``.
    rolling_windows : dict[str, str] | None
        Window label → pandas offset alias mapping.
    lag_steps : list[int] | None
        Lag steps, e.g. ``[1, 5, 15]``.
    roc_periods : list[int] | None
        Rate-of-change periods.
    fourier_periods : list[float] | None
        Seasonality periods for Fourier features.
    n_fourier_harmonics : int
        Number of Fourier harmonics per period.
    correlation_window : str
        Rolling window for cross-sensor correlations.
    zscore_mode : str
        ``"global"`` (fit once) or ``"rolling"`` (online).
    include_fourier : bool
        Whether to include Fourier features.
    include_cross_corr : bool
        Whether to include cross-sensor correlation features.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted feature engineering pipeline.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.read_csv("data/sample_iot_data.csv", parse_dates=["timestamp"])
    >>> df = df.sort_values("timestamp").set_index("timestamp")
    >>> pipeline = build_feature_pipeline()
    >>> X = pipeline.fit_transform(df)
    >>> print(X.shape)
    """
    cols   = sensor_columns or DEFAULT_SENSOR_COLS
    wins   = rolling_windows or ROLLING_WINDOWS
    lags   = lag_steps or [1, 5, 15]
    rocs   = roc_periods or [1]
    f_pds  = fourier_periods or [1440.0, 10080.0]

    steps: list[tuple[str, BaseEstimator]] = [
        ("imputer_pre",  DataFrameImputer(strategy="median")),
        ("rolling_stats", RollingStatisticsTransformer(columns=cols, windows=wins)),
        ("lag_features",  LagFeaturesTransformer(columns=cols, lags=lags)),
        ("roc_features",  RateOfChangeTransformer(columns=cols, periods=rocs)),
        ("zscore",        ZScoreTransformer(columns=cols, mode=zscore_mode, robust=True)),
    ]

    if include_fourier:
        steps.append(
            ("fourier", FourierFeaturesTransformer(periods=f_pds, n_harmonics=n_fourier_harmonics))
        )

    if include_cross_corr:
        steps.append(
            ("cross_corr", CrossSensorCorrelationTransformer(
                columns=cols[:4],          # limit to top-4 cols to avoid O(n²) explosion
                window=correlation_window,
            ))
        )

    steps += [
        ("imputer_post", DataFrameImputer(strategy="median")),
        ("selector",     ColumnSelector(drop_non_numeric=True)),
    ]

    return Pipeline(steps=steps)


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import sys

    # Quick smoke-test: generate random data and run the pipeline
    rng = np.random.default_rng(42)
    n   = 500

    index = pd.date_range("2024-01-01", periods=n, freq="1min")
    data  = {
        col: rng.normal(loc=50.0, scale=5.0, size=n).tolist()
        for col in DEFAULT_SENSOR_COLS
    }
    df = pd.DataFrame(data, index=index)

    # Inject a few NaNs to test imputation
    df.iloc[10:15, 0] = np.nan

    pipe = build_feature_pipeline(
        sensor_columns=["temperature", "pressure", "current_draw", "voltage"],
        include_fourier=True,
        include_cross_corr=True,
    )
    X_out = pipe.fit_transform(df)
    print(f"Input  shape: {df.shape}")
    print(f"Output shape: {X_out.shape}")
    print(f"Feature names ({len(X_out.columns)}):\n  " + "\n  ".join(X_out.columns.tolist()))
    print("\nSmoke-test PASSED ✓")
