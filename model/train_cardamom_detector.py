#!/usr/bin/env python3
"""Session-aware Cardamom-versus-Air training for BME688 recordings."""

from __future__ import annotations

import argparse
import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

WINDOW_SIZE = 10
WINDOW_STEP = 5
WARMUP_SAMPLES = 30
SENSOR_ERROR_OHMS = 6_000_000
CLASSES = ("Air", "Cardamom")
FEATURE_NAMES = (
    "gas_mean", "gas_median", "gas_std", "gas_min", "gas_max", "gas_range",
    "gas_cv", "gas_skewness", "gas_kurtosis", "gas_slope",
    "temperature_mean", "temperature_std", "temperature_slope",
    "humidity_mean", "humidity_std", "humidity_slope",
)


@dataclass(frozen=True)
class Recording:
    path: Path
    label: str
    session: str


def identify_recording(path: Path) -> Recording | None:
    """Accept only explicit `air_sessionNN` / `cardamom_sessionNN` recordings."""
    match = re.fullmatch(r"(air|clean_air|cardamom)_session(\d+)", path.stem.lower())
    if not match:
        return None
    raw_label, session = match.groups()
    return Recording(path, "Air" if raw_label in {"air", "clean_air"} else "Cardamom", session)


def discover_recordings(data_dir: Path) -> list[Recording]:
    return [recording for path in sorted(data_dir.glob("*.bmerawdata")) if (recording := identify_recording(path))]


def read_recording(recording: Recording) -> pd.DataFrame:
    with recording.path.open(encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    rows = payload["rawDataBody"]["dataBlock"]
    if not rows:
        raise ValueError(f"{recording.path.name}: no readings")

    frame = pd.DataFrame({
        "timestamp_ms": [row[2] for row in rows],
        "temperature": [row[4] for row in rows],
        "humidity": [row[6] for row in rows],
        "gas_ohms": [row[7] for row in rows],
    }).iloc[WARMUP_SAMPLES:].copy()
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    frame = frame[(frame.gas_ohms > 0) & (frame.gas_ohms < SENSOR_ERROR_OHMS)]
    if len(frame) < WINDOW_SIZE:
        raise ValueError(f"{recording.path.name}: fewer than {WINDOW_SIZE} valid post-warmup readings")
    frame["label"] = recording.label
    frame["session"] = recording.session
    return frame.reset_index(drop=True)


def slope(values: np.ndarray) -> float:
    return float(np.polyfit(np.arange(len(values)), values, 1)[0])


def gas_features(values: np.ndarray) -> list[float]:
    mean = float(values.mean())
    standard_deviation = float(values.std(ddof=0))
    return [
        mean, float(np.median(values)), standard_deviation, float(values.min()), float(values.max()),
        float(values.max() - values.min()), standard_deviation / mean if mean else 0.0,
        float(stats.skew(values, bias=True)), float(stats.kurtosis(values, bias=True)), slope(values),
    ]


def summary_features(values: np.ndarray) -> list[float]:
    return [float(values.mean()), float(values.std(ddof=0)), slope(values)]


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    vectors: list[list[float]] = []
    for start in range(0, len(frame) - WINDOW_SIZE + 1, WINDOW_STEP):
        window = frame.iloc[start:start + WINDOW_SIZE]
        values = gas_features(window.gas_ohms.to_numpy(dtype=float))
        values += summary_features(window.temperature.to_numpy(dtype=float))
        values += summary_features(window.humidity.to_numpy(dtype=float))
        vectors.append(values + [window.label.iat[0], window.session.iat[0]])
    return pd.DataFrame(vectors, columns=[*FEATURE_NAMES, "label", "session"])


def build_feature_table(recordings: list[Recording]) -> pd.DataFrame:
    return pd.concat([make_features(read_recording(recording)) for recording in recordings], ignore_index=True)


def parse_session_list(value: str) -> set[str]:
    return {item.strip().zfill(2) for item in value.split(",") if item.strip()}


def validate_split(table: pd.DataFrame, sessions: set[str], split_name: str) -> pd.DataFrame:
    subset = table[table.session.isin(sessions)].copy()
    found = set(subset.label.unique())
    if found != set(CLASSES):
        raise ValueError(f"{split_name} must include both {CLASSES}; found {sorted(found)}")
    return subset


def inspect(data_dir: Path) -> int:
    recordings = discover_recordings(data_dir)
    legacy = sorted(path.name for path in data_dir.glob("*.bmerawdata") if identify_recording(path) is None)
    if not recordings:
        print("No correctly named training recordings found.")
    else:
        rows = []
        for recording in recordings:
            frame = read_recording(recording)
            rows.append({"file": recording.path.name, "class": recording.label, "session": recording.session,
                         "valid_samples": len(frame), "gas_median_ohms": round(frame.gas_ohms.median(), 1)})
        print(pd.DataFrame(rows).to_string(index=False))
    if legacy:
        print("\nLegacy/reference files (not used for training):\n  " + "\n  ".join(legacy))
    print("\nRequired: Air and Cardamom files for sessions 01–04.")
    return 0


def train(data_dir: Path, train_sessions: set[str], validation_session: str, test_session: str) -> int:
    if validation_session in train_sessions or test_session in train_sessions or validation_session == test_session:
        raise ValueError("Training, validation, and test session IDs must not overlap")
    table = build_feature_table(discover_recordings(data_dir))
    train_set = validate_split(table, train_sessions, "Training split")
    validation_set = validate_split(table, {validation_session}, "Validation split")
    test_set = validate_split(table, {test_session}, "Test split")
    X_train, y_train = train_set[list(FEATURE_NAMES)], train_set.label
    X_validation, y_validation = validation_set[list(FEATURE_NAMES)], validation_set.label
    X_test, y_test = test_set[list(FEATURE_NAMES)], test_set.label

    scaler = StandardScaler().fit(X_train)
    model = RandomForestClassifier(
        n_estimators=100, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42,
    ).fit(scaler.transform(X_train), y_train)
    results = {}
    for name, features, labels in (("validation", X_validation, y_validation), ("test", X_test, y_test)):
        prediction = model.predict(scaler.transform(features))
        results[name] = {
            "accuracy": float(accuracy_score(labels, prediction)),
            "confusion_matrix": confusion_matrix(labels, prediction, labels=CLASSES).tolist(),
            "report": classification_report(labels, prediction, labels=CLASSES, output_dict=True, zero_division=0),
        }
    artifacts = Path(__file__).parent / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with (artifacts / "cardamom_air_model.pkl").open("wb") as handle:
        pickle.dump(model, handle)
    with (artifacts / "scaler.pkl").open("wb") as handle:
        pickle.dump(scaler, handle)
    report = {"classes": CLASSES, "feature_names": FEATURE_NAMES, "window_size": WINDOW_SIZE,
              "window_step": WINDOW_STEP, "warmup_samples": WARMUP_SAMPLES, "train_sessions": sorted(train_sessions),
              "validation_session": validation_session, "test_session": test_session, "results": results}
    (artifacts / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved model artefacts to {artifacts}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for command in (commands.add_parser("inspect"), commands.add_parser("train")):
        command.add_argument("--data-dir", type=Path, default=Path(__file__).parent.parent / "data")
    train_command = commands.choices["train"]
    train_command.add_argument("--train-sessions", required=True)
    train_command.add_argument("--validation-session", required=True)
    train_command.add_argument("--test-session", required=True)
    arguments = parser.parse_args()
    if arguments.command == "inspect":
        return inspect(arguments.data_dir)
    return train(arguments.data_dir, parse_session_list(arguments.train_sessions),
                 arguments.validation_session.zfill(2), arguments.test_session.zfill(2))


if __name__ == "__main__":
    raise SystemExit(main())
