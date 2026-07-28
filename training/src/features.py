"""Feature extraction shared by V2 training and replay validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dataset import Session


ALL_FEATURES = (
    "gas_mean", "gas_median", "gas_std", "gas_min", "gas_max", "gas_range", "gas_cv",
    "gas_skew", "gas_kurtosis", "gas_slope", "temp_mean", "temp_std", "humidity_mean", "humidity_std",
)


def _shape_features(values: np.ndarray, mean: float, std: float) -> tuple[float, float]:
    if std <= 1e-12:
        return 0.0, 0.0
    z = (values - mean) / std
    return float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0)


def extract_windows(session: Session, window_size: int, step: int) -> pd.DataFrame:
    rows: list[list[object]] = []
    frame = session.samples
    x = np.arange(window_size, dtype=float)
    for start in range(0, len(frame) - window_size + 1, step):
        window = frame.iloc[start:start + window_size]
        gas = window.gas.to_numpy(float)
        mean = float(gas.mean())
        std = float(gas.std(ddof=0))
        skewness, kurtosis = _shape_features(gas, mean, std)
        slope = float(np.polyfit(x, gas, 1)[0]) if window_size > 1 else 0.0
        rows.append([
            mean, float(np.median(gas)), std, float(gas.min()), float(gas.max()),
            float(gas.max() - gas.min()), std / mean if mean else 0.0, skewness, kurtosis, slope,
            float(window.temperature.mean()), float(window.temperature.std(ddof=0)),
            float(window.humidity.mean()), float(window.humidity.std(ddof=0)),
            session.label, session.session_id, start, start + window_size - 1,
        ])
    return pd.DataFrame(rows, columns=[*ALL_FEATURES, "label", "session_id", "window_start", "window_end"])
