"""
generate_sample_data.py
=======================
Synthetic IoT sensor dataset generator for the Intelligent Real-Time
Anomaly Detection platform.

Generates 50 000 rows of labelled sensor readings from 10 virtual sensors,
with a configurable anomaly rate (default 5 %).

Anomaly patterns injected
--------------------------
1. **Sudden spike**   – One or more features jump to 4–6 σ for 1–10 readings.
2. **Slow drift**     – A feature linearly drifts +3 σ over 30–90 readings.
3. **Flatline**       – A feature becomes constant (sensor stuck / dead).
4. **Oscillation**    – A feature oscillates with abnormally high frequency/amplitude.

Output files
------------
``data/sample_iot_data.csv``   — feature matrix with all sensor columns
``data/sample_iot_labels.csv`` — binary labels (1 = anomaly, 0 = normal)

Usage::

    python data/generate_sample_data.py \\
        --n-rows 50000 \\
        --n-sensors 10 \\
        --anomaly-rate 0.05 \\
        --seed 42 \\
        --output-dir data/

    # Quick test with fewer rows
    python data/generate_sample_data.py --n-rows 5000
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("data_generator")


# ---------------------------------------------------------------------------
# Sensor physical parameter ranges (mean, std) for each feature
# ---------------------------------------------------------------------------

SENSOR_PARAMS: dict[str, tuple[float, float]] = {
    "temperature":  (65.0,  8.0),   # °C   (industrial motor temperature)
    "pressure":     (101500.0, 500.0),  # Pa   (inlet pressure)
    "vibration":    (0.30,  0.05),   # m/s²
    "humidity":     (55.0,  10.0),   # %
    "current_draw": (12.0,  1.5),    # A
    "voltage":      (220.0, 3.0),    # V
    "rpm":          (1440.0, 30.0),  # RPM  (synchronous motor at 50 Hz)
    "flow_rate":    (8.5,   0.8),    # L/min
}

FEATURE_COLS: list[str] = list(SENSOR_PARAMS.keys())


# ---------------------------------------------------------------------------
# Normal signal generator
# ---------------------------------------------------------------------------


def generate_normal_signal(
    feature: str,
    n: int,
    rng: np.random.Generator,
    add_trend: bool = False,
    add_daily_cycle: bool = True,
) -> np.ndarray:
    """
    Generate a realistic normal time-series signal for a single feature.

    Adds optional:
    - A very slow linear drift (simulates gradual wear)
    - A sinusoidal daily cycle (simulates ambient temperature effects)

    Parameters
    ----------
    feature : str
        Feature name (must be a key in ``SENSOR_PARAMS``).
    n : int
        Number of samples to generate.
    rng : np.random.Generator
        NumPy random generator for reproducibility.
    add_trend : bool
        Add a slow upward trend of 0.5 σ over the full period.
    add_daily_cycle : bool
        Add a sinusoidal diurnal component (amplitude 0.3 σ, period 1440 samples).

    Returns
    -------
    np.ndarray
        Float64 array of shape ``(n,)``.
    """
    mean, std = SENSOR_PARAMS[feature]

    # White noise baseline
    signal = rng.normal(loc=mean, scale=std, size=n)

    # AR(1) smoothing for temporal correlation (ρ = 0.7)
    for t in range(1, n):
        signal[t] = 0.7 * signal[t - 1] + 0.3 * (mean + rng.normal(0, std))

    if add_daily_cycle:
        t_idx  = np.arange(n, dtype=np.float64)
        cycle  = 0.3 * std * np.sin(2 * np.pi * t_idx / 1440.0)
        signal += cycle

    if add_trend:
        trend  = np.linspace(0, 0.5 * std, n)
        signal += trend

    return signal


# ---------------------------------------------------------------------------
# Anomaly pattern injectors
# ---------------------------------------------------------------------------


def inject_spike(
    signal: np.ndarray,
    mean: float,
    std: float,
    rng: np.random.Generator,
    duration: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject a sudden spike anomaly at a random location.

    The spike value is drawn from N(mean ± 5σ, 0.5σ), making it clearly
    anomalous. The labels for affected indices are set to 1.

    Parameters
    ----------
    signal : np.ndarray
        Input signal to modify in-place.
    mean : float
        Feature mean.
    std : float
        Feature standard deviation.
    rng : np.random.Generator
        Random generator.
    duration : int | None
        Spike duration in samples. Random in [1, 10] if None.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Modified signal and boolean anomaly mask.
    """
    n        = len(signal)
    duration = duration or int(rng.integers(1, 10))
    start    = int(rng.integers(0, n - duration))
    end      = start + duration

    direction  = rng.choice([-1, 1])
    spike_val  = mean + direction * rng.uniform(4.0, 6.0) * std
    signal[start:end] = spike_val

    mask = np.zeros(n, dtype=bool)
    mask[start:end] = True
    return signal, mask


def inject_drift(
    signal: np.ndarray,
    mean: float,
    std: float,
    rng: np.random.Generator,
    duration: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject a slow linear drift anomaly.

    The signal gradually shifts by +3σ over ``duration`` samples.

    Parameters
    ----------
    signal : np.ndarray
        Input signal.
    mean : float
        Feature mean.
    std : float
        Feature std.
    rng : np.random.Generator
        Random generator.
    duration : int | None
        Drift duration. Random in [30, 90] if None.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Modified signal and boolean anomaly mask.
    """
    n        = len(signal)
    duration = duration or int(rng.integers(30, 90))
    start    = int(rng.integers(0, n - duration))
    end      = start + duration

    drift   = np.linspace(0, 3.0 * std, duration)
    signal[start:end] += drift

    mask = np.zeros(n, dtype=bool)
    mask[start:end] = True
    return signal, mask


def inject_flatline(
    signal: np.ndarray,
    mean: float,
    std: float,
    rng: np.random.Generator,
    duration: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject a flatline (sensor stuck) anomaly.

    The signal becomes constant at a value slightly offset from the mean,
    simulating a stuck or dead sensor reading.

    Parameters
    ----------
    signal : np.ndarray
        Input signal.
    mean : float
        Feature mean.
    std : float
        Feature std.
    rng : np.random.Generator
        Random generator.
    duration : int | None
        Flatline duration. Random in [10, 60] if None.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Modified signal and boolean anomaly mask.
    """
    n        = len(signal)
    duration = duration or int(rng.integers(10, 60))
    start    = int(rng.integers(0, n - duration))
    end      = start + duration

    flat_value = mean + rng.uniform(-0.1, 0.1) * std
    signal[start:end] = flat_value

    mask = np.zeros(n, dtype=bool)
    mask[start:end] = True
    return signal, mask


def inject_oscillation(
    signal: np.ndarray,
    mean: float,
    std: float,
    rng: np.random.Generator,
    duration: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject a high-frequency / high-amplitude oscillation anomaly.

    This simulates mechanical resonance or control system instability.

    Parameters
    ----------
    signal : np.ndarray
        Input signal.
    mean : float
        Feature mean.
    std : float
        Feature std.
    rng : np.random.Generator
        Random generator.
    duration : int | None
        Oscillation duration in samples.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Modified signal and boolean anomaly mask.
    """
    n        = len(signal)
    duration = duration or int(rng.integers(20, 60))
    start    = int(rng.integers(0, n - duration))
    end      = start + duration

    t_sub    = np.arange(duration, dtype=np.float64)
    freq     = rng.uniform(0.05, 0.2)     # cycles per sample (abnormally fast)
    amp      = rng.uniform(2.0, 3.5) * std
    osc      = amp * np.sin(2 * np.pi * freq * t_sub)
    signal[start:end] += osc

    mask = np.zeros(n, dtype=bool)
    mask[start:end] = True
    return signal, mask


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------


def generate_dataset(
    n_rows: int = 50_000,
    n_sensors: int = 10,
    anomaly_rate: float = 0.05,
    seed: int = 42,
    freq_minutes: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate a synthetic multi-sensor IoT dataset with injected anomalies.

    Parameters
    ----------
    n_rows : int
        Total number of rows across all sensors.
    n_sensors : int
        Number of virtual sensor devices.
    anomaly_rate : float
        Target fraction of anomalous rows (approximate).
    seed : int
        Random seed for reproducibility.
    freq_minutes : int
        Sampling frequency in minutes.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(data_df, labels_df)``
        - ``data_df`` has columns: ``timestamp``, ``sensor_id``, + feature cols
        - ``labels_df`` has columns: ``timestamp``, ``sensor_id``, ``label``

    Notes
    -----
    The actual anomaly rate may differ slightly from ``anomaly_rate`` because
    anomaly injection is random and anomalous windows may overlap.
    """
    rng = np.random.default_rng(seed)

    rows_per_sensor = n_rows // n_sensors
    all_data:   list[pd.DataFrame] = []
    all_labels: list[pd.DataFrame] = []

    anomaly_patterns = [inject_spike, inject_drift, inject_flatline, inject_oscillation]
    pattern_names    = ["spike", "drift", "flatline", "oscillation"]

    for sensor_idx in range(n_sensors):
        sensor_id = f"SENSOR_{sensor_idx:03d}"
        n         = rows_per_sensor

        # Timestamps: each sensor starts at a slightly different time
        start_ts = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=sensor_idx)
        ts_index = pd.date_range(
            start=start_ts, periods=n, freq=f"{freq_minutes}min"
        )

        # Generate normal signals for each feature
        signals: dict[str, np.ndarray] = {}
        for feat in FEATURE_COLS:
            signals[feat] = generate_normal_signal(
                feat, n, rng,
                add_trend       = (sensor_idx % 3 == 0),
                add_daily_cycle = True,
            )

        # Anomaly mask for this sensor
        anomaly_mask = np.zeros(n, dtype=bool)

        # Calculate how many anomaly events to inject
        target_anomaly_samples = int(n * anomaly_rate)
        injected = 0
        max_injections = 30

        for injection_num in range(max_injections):
            if injected >= target_anomaly_samples:
                break

            # Pick a random feature and a random pattern
            feat    = rng.choice(FEATURE_COLS)
            pattern = rng.choice(anomaly_patterns)
            mean, std = SENSOR_PARAMS[feat]

            try:
                signals[feat], event_mask = pattern(
                    signals[feat].copy(), mean, std, rng
                )
                anomaly_mask |= event_mask
                injected += int(event_mask.sum())
                logger.debug(
                    "Sensor %s | Injected %s on %s | total anomalous: %d",
                    sensor_id, pattern.__name__, feat, injected,
                )
            except Exception as e:
                logger.warning("Injection failed: %s", e)

        # Assemble sensor DataFrame
        df_sensor = pd.DataFrame(signals, index=ts_index)
        df_sensor.index.name = "timestamp"
        df_sensor["sensor_id"] = sensor_id
        df_sensor = df_sensor.reset_index()

        df_labels = pd.DataFrame({
            "timestamp": ts_index,
            "sensor_id": sensor_id,
            "label":     anomaly_mask.astype(int),
        })

        actual_rate = anomaly_mask.mean()
        logger.info(
            "Sensor %-12s | rows=%d | anomaly_rate=%.3f",
            sensor_id, n, actual_rate,
        )

        all_data.append(df_sensor)
        all_labels.append(df_labels)

    data_df   = pd.concat(all_data,   ignore_index=True)
    labels_df = pd.concat(all_labels, ignore_index=True)

    # Sort chronologically
    data_df   = data_df.sort_values(["timestamp", "sensor_id"]).reset_index(drop=True)
    labels_df = labels_df.sort_values(["timestamp", "sensor_id"]).reset_index(drop=True)

    overall_rate = labels_df["label"].mean()
    logger.info(
        "Dataset generated | total_rows=%d | overall_anomaly_rate=%.4f",
        len(data_df), overall_rate,
    )
    return data_df, labels_df


# ---------------------------------------------------------------------------
# Column ordering for output CSVs
# ---------------------------------------------------------------------------

DATA_COLUMNS = ["timestamp", "sensor_id"] + FEATURE_COLS
LABEL_COLUMNS = ["timestamp", "sensor_id", "label"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate synthetic IoT sensor data with labelled anomalies.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n-rows",       type=int,   default=50_000,
                   help="Total number of rows (across all sensors)")
    p.add_argument("--n-sensors",    type=int,   default=10,
                   help="Number of virtual sensors")
    p.add_argument("--anomaly-rate", type=float, default=0.05,
                   help="Target fraction of anomalous rows")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--freq-minutes", type=int,   default=1,
                   help="Sampling frequency in minutes")
    p.add_argument("--output-dir",   type=Path,  default=Path("data/"),
                   help="Directory to save generated CSV files")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()

    logger.info(
        "Generating dataset: n_rows=%d, n_sensors=%d, anomaly_rate=%.2f, seed=%d",
        args.n_rows, args.n_sensors, args.anomaly_rate, args.seed,
    )

    data_df, labels_df = generate_dataset(
        n_rows       = args.n_rows,
        n_sensors    = args.n_sensors,
        anomaly_rate = args.anomaly_rate,
        seed         = args.seed,
        freq_minutes = args.freq_minutes,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path   = output_dir / "sample_iot_data.csv"
    labels_path = output_dir / "sample_iot_labels.csv"

    data_df[DATA_COLUMNS].to_csv(data_path,   index=False)
    labels_df[LABEL_COLUMNS].to_csv(labels_path, index=False)

    logger.info("Data   saved to: %s  (%d rows, %d cols)",
                data_path,   len(data_df),   len(DATA_COLUMNS))
    logger.info("Labels saved to: %s  (%d rows)",
                labels_path, len(labels_df))

    # Quick sanity check
    reloaded = pd.read_csv(data_path, parse_dates=["timestamp"])
    assert len(reloaded) == len(data_df), "Row count mismatch after save!"
    logger.info("Sanity check passed ✓")

    # Print summary statistics
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"  Total rows:       {len(data_df):,}")
    print(f"  Sensors:          {data_df['sensor_id'].nunique()}")
    print(f"  Anomaly rate:     {labels_df['label'].mean():.4f} ({labels_df['label'].sum():,} anomalous rows)")
    print(f"  Features:         {FEATURE_COLS}")
    print(f"  Date range:       {data_df['timestamp'].min()} -> {data_df['timestamp'].max()}")
    print(f"\nPer-sensor anomaly rates:")
    per_sensor = labels_df.groupby("sensor_id")["label"].mean()
    for sid, rate in per_sensor.items():
        print(f"  {sid}:  {rate:.4f}")
    print("=" * 60)
