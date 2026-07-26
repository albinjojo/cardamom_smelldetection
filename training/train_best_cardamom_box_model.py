#!/usr/bin/env python3
"""Train and select a Cardamom Box versus Normal Air BME688 classifier.

Expected files in ../data:
  normal_air_session01.bmerawdata, cardamom_box_session01.bmerawdata, ...

The session IDs supplied on the command line are kept strictly separate:
training sessions fit the model, validation chooses it, and the test session
is evaluated only after selection.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

WINDOW_SIZE = 10
WINDOW_STEP = 5
WARMUP_SAMPLES = 30
INVALID_GAS_LIMIT = 6_000_000
LABELS = ("Normal air", "Cardamom")
FEATURES = (
    "gas_mean", "gas_median", "gas_std", "gas_min", "gas_max", "gas_range",
    "gas_cv", "gas_skewness", "gas_kurtosis", "gas_slope",
    "temperature_mean", "temperature_std", "temperature_slope",
    "humidity_mean", "humidity_std", "humidity_slope",
)


def recording_info(path: Path) -> tuple[str, str] | None:
    pattern = r"(normal_air|air|clean_air|cardamom_box|cardamom)_session(\d+)"
    match = re.fullmatch(pattern, path.stem.lower())
    if not match:
        return None
    kind, session = match.groups()
    label = "Cardamom" if kind in {"cardamom_box", "cardamom"} else "Normal air"
    return label, session.zfill(2)


def load_recording(path: Path, label: str, session: str) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    rows = payload["rawDataBody"]["dataBlock"]
    frame = pd.DataFrame({
        "timestamp_ms": [row[2] for row in rows],
        "temperature": [row[4] for row in rows],
        "humidity": [row[6] for row in rows],
        "gas": [row[7] for row in rows],
    }).apply(pd.to_numeric, errors="coerce")
    frame = frame.iloc[WARMUP_SAMPLES:].dropna()
    frame = frame[(frame.gas > 0) & (frame.gas < INVALID_GAS_LIMIT)].copy()
    if len(frame) < WINDOW_SIZE:
        raise ValueError(f"{path.name}: not enough valid readings after cleaning")
    gaps = frame.timestamp_ms.diff().dropna()
    median_gap_ms = float(gaps.median()) if not gaps.empty else 0.0
    if not 750 <= median_gap_ms <= 1_250:
        raise ValueError(f"{path.name}: expected ~1-second samples; median gap is {median_gap_ms:.0f} ms")
    frame["label"] = label
    frame["session"] = session
    frame["source_file"] = path.name
    return frame.reset_index(drop=True)


def slope(values: np.ndarray) -> float:
    return float(np.polyfit(np.arange(len(values)), values, 1)[0])


def feature_row(window: pd.DataFrame) -> list[float]:
    gas = window.gas.to_numpy(float)
    temperature = window.temperature.to_numpy(float)
    humidity = window.humidity.to_numpy(float)
    gas_mean = float(gas.mean())
    gas_std = float(gas.std(ddof=0))
    return [
        gas_mean, float(np.median(gas)), gas_std, float(gas.min()), float(gas.max()),
        float(gas.max() - gas.min()), gas_std / gas_mean if gas_mean else 0.0,
        float(skew(gas, bias=True)), float(kurtosis(gas, bias=True)), slope(gas),
        float(temperature.mean()), float(temperature.std(ddof=0)), slope(temperature),
        float(humidity.mean()), float(humidity.std(ddof=0)), slope(humidity),
    ]


def build_feature_table(data_dir: Path) -> pd.DataFrame:
    recordings: list[pd.DataFrame] = []
    ignored: list[str] = []
    for path in sorted(data_dir.glob("*.bmerawdata")):
        info = recording_info(path)
        if info is None:
            ignored.append(path.name)
            continue
        recordings.append(load_recording(path, *info))
    if ignored:
        print("Ignored files with non-training names:", ", ".join(ignored))
    if not recordings:
        raise ValueError("No files match the required session filename pattern")

    output: list[list[object]] = []
    for recording in recordings:
        for start in range(0, len(recording) - WINDOW_SIZE + 1, WINDOW_STEP):
            window = recording.iloc[start:start + WINDOW_SIZE]
            output.append(feature_row(window) + [window.label.iat[0], window.session.iat[0], window.source_file.iat[0]])
    return pd.DataFrame(output, columns=[*FEATURES, "label", "session", "source_file"])


def parse_sessions(value: str) -> set[str]:
    return {item.strip().zfill(2) for item in value.split(",") if item.strip()}


def split_for_sessions(table: pd.DataFrame, sessions: set[str], name: str) -> tuple[pd.DataFrame, pd.Series]:
    subset = table[table.session.isin(sessions)].copy()
    found = set(subset.label.unique())
    if found != set(LABELS):
        raise ValueError(f"{name} must include one recording for every class; found {sorted(found)}")
    return subset.loc[:, FEATURES], subset.label


def candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5_000, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("scale", StandardScaler()),
            ("model", RandomForestClassifier(
                n_estimators=300, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]),
        "extra_trees": Pipeline([
            ("scale", StandardScaler()),
            ("model", ExtraTreesClassifier(
                n_estimators=300, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]),
    }


def evaluate(model: Pipeline, features: pd.DataFrame, labels: pd.Series) -> dict[str, object]:
    prediction = model.predict(features)
    recall = recall_score(labels, prediction, labels=list(LABELS), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(labels, prediction)),
        "normal_air_recall": float(recall[0]),
        "cardamom_recall": float(recall[1]),
        "balanced_recall": float(np.mean(recall)),
        "confusion_matrix": confusion_matrix(labels, prediction, labels=list(LABELS)).tolist(),
        "classification_report": classification_report(labels, prediction, labels=list(LABELS), output_dict=True, zero_division=0),
    }


def selection_key(metrics: dict[str, object]) -> tuple[float, float, float]:
    # A model that misses either class is unsuitable, even if its accuracy is high.
    return (min(float(metrics["normal_air_recall"]), float(metrics["cardamom_recall"])),
            float(metrics["balanced_recall"]), float(metrics["accuracy"]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent.parent / "data")
    parser.add_argument("--train-sessions", default="01,02")
    parser.add_argument("--validation-session", default="03")
    parser.add_argument("--test-session", default="04")
    args = parser.parse_args()
    train_sessions = parse_sessions(args.train_sessions)
    validation_session = args.validation_session.zfill(2)
    test_session = args.test_session.zfill(2)
    if validation_session in train_sessions or test_session in train_sessions or validation_session == test_session:
        raise ValueError("Training, validation and test session IDs must be different")

    table = build_feature_table(args.data_dir)
    inventory = table.groupby(["session", "label", "source_file"], as_index=False).size()
    print("Dataset inventory:\n", inventory.to_string(index=False))
    train_x, train_y = split_for_sessions(table, train_sessions, "Training split")
    validation_x, validation_y = split_for_sessions(table, {validation_session}, "Validation split")
    test_x, test_y = split_for_sessions(table, {test_session}, "Test split")

    benchmark: dict[str, dict[str, object]] = {}
    trained: dict[str, Pipeline] = {}
    for name, model in candidates().items():
        model.fit(train_x, train_y)
        metrics = evaluate(model, validation_x, validation_y)
        benchmark[name] = metrics
        trained[name] = model
        print(f"{name}: validation balanced recall={metrics['balanced_recall']:.3f}, "
              f"cardamom recall={metrics['cardamom_recall']:.3f}, normal-air recall={metrics['normal_air_recall']:.3f}")

    winner = max(benchmark, key=lambda name: selection_key(benchmark[name]))
    selected = trained[winner]
    test_metrics = evaluate(selected, test_x, test_y)
    print(f"\nSelected model: {winner}")
    print(json.dumps(test_metrics, indent=2))

    # Feature limits allow the ESP32 policy to return Uncertain for unfamiliar conditions.
    feature_limits = {
        feature: {"low": float(train_x[feature].quantile(0.01)), "high": float(train_x[feature].quantile(0.99))}
        for feature in FEATURES
    }
    output_dir = Path(__file__).parent / "artifacts"
    output_dir.mkdir(exist_ok=True)
    bundle = {
        "model": selected,
        "labels": LABELS,
        "features": FEATURES,
        "window_size": WINDOW_SIZE,
        "window_step": WINDOW_STEP,
        "warmup_samples": WARMUP_SAMPLES,
        "confidence_threshold": 0.70,
        "feature_limits": feature_limits,
        "selection": {"winner": winner, "validation": benchmark[winner], "test": test_metrics},
    }
    with (output_dir / "cardamom_box_model_bundle.pkl").open("wb") as handle:
        pickle.dump(bundle, handle)
    (output_dir / "model_benchmark.json").write_text(
        json.dumps({"validation_benchmark": benchmark, "selected_model": winner, "final_test": test_metrics}, indent=2), encoding="utf-8"
    )
    table.to_csv(output_dir / "feature_dataset.csv", index=False)
    print(f"\nSaved model bundle and benchmark report to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
