#!/usr/bin/env python3
"""Create a session-01 Cardamom-vs-Air prototype from fresh paired recordings.

This is intentionally separate from the final session-aware trainer.  It uses
chronological non-overlapping windows from one recording per class and must
never be presented as a final validation result.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).parent.parent / "data"
FILES = {"Cardamom": "cardamom_box_session01.bmerawdata", "Normal air": "normal_air_session01.bmerawdata"}
WINDOW = 10
STEP = 10  # non-overlapping windows: reduces leakage within this provisional baseline
# The converter already removed the unstable pre-recording period.
WARMUP = 0
ALL_FEATURES = ("gas_mean", "gas_median", "gas_std", "gas_min", "gas_max", "gas_range", "gas_cv",
                "gas_skew", "gas_kurtosis", "gas_slope", "temp_mean", "temp_std", "humidity_mean", "humidity_std")
# With only one old session per class, temperature and humidity are collection-session
# confounders rather than reliable smell signals.  Use gas features only until new
# multi-day recordings make those environmental features safe to include.
MODEL_FEATURES = ALL_FEATURES[:10]


def load(path: Path, label: str) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    rows = payload["rawDataBody"]["dataBlock"]
    frame = pd.DataFrame({"time": [row[2] for row in rows], "temp": [row[4] for row in rows],
                          "humidity": [row[6] for row in rows], "gas": [row[7] for row in rows]})
    frame = frame.apply(pd.to_numeric, errors="coerce").iloc[WARMUP:].dropna()
    frame = frame[(frame.gas > 0) & (frame.gas < 6_000_000)].copy()
    # Fresh recordings are one-second samples; normalization also bridges any
    # occasional dropped serial-monitor line.
    target_time = np.arange(frame.time.iloc[0], frame.time.iloc[-1] + 1, 1000.0)
    regular = pd.DataFrame({"time": target_time})
    for column in ("gas", "temp", "humidity"):
        regular[column] = np.interp(target_time, frame.time.to_numpy(float), frame[column].to_numpy(float))
    regular["label"] = label
    return regular


def slope(values: np.ndarray) -> float:
    return float(np.polyfit(np.arange(len(values)), values, 1)[0])


def features(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for start in range(0, len(frame) - WINDOW + 1, STEP):
        w = frame.iloc[start:start + WINDOW]
        gas = w.gas.to_numpy(float)
        mean, std = float(gas.mean()), float(gas.std(ddof=0))
        rows.append([mean, float(np.median(gas)), std, float(gas.min()), float(gas.max()), float(gas.max()-gas.min()),
                     std / mean if mean else 0.0, float(skew(gas)), float(kurtosis(gas)), slope(gas),
                     float(w.temp.mean()), float(w.temp.std(ddof=0)), float(w.humidity.mean()), float(w.humidity.std(ddof=0)),
                     w.label.iat[0]])
    return pd.DataFrame(rows, columns=[*ALL_FEATURES, "label"])


def chronological_split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splits = [[], [], []]
    for _, group in table.groupby("label", sort=False):
        first = int(len(group) * 0.60)
        second = int(len(group) * 0.80)
        splits[0].append(group.iloc[:first])
        splits[1].append(group.iloc[first:second])
        splits[2].append(group.iloc[second:])
    return tuple(pd.concat(part, ignore_index=True) for part in splits)


def score(model: Pipeline, table: pd.DataFrame) -> dict[str, object]:
    truth = table.label
    predicted = model.predict(table.loc[:, MODEL_FEATURES])
    return {"accuracy": float(accuracy_score(truth, predicted)),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=["Normal air", "Cardamom"]).tolist(),
            "report": classification_report(truth, predicted, output_dict=True, zero_division=0)}


def main() -> int:
    missing = [name for name in FILES.values() if not (DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError("Missing: " + ", ".join(missing))
    table = pd.concat([features(load(DATA_DIR / filename, label)) for label, filename in FILES.items()], ignore_index=True)
    train, validation, test = chronological_split(table)
    candidates = {
        "logistic_regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000, class_weight="balanced"))]),
        "random_forest": Pipeline([("scale", StandardScaler()), ("model", RandomForestClassifier(n_estimators=250, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42))]),
        "extra_trees": Pipeline([("scale", StandardScaler()), ("model", ExtraTreesClassifier(n_estimators=250, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42))]),
    }
    results, trained = {}, {}
    for name, model in candidates.items():
        model.fit(train.loc[:, MODEL_FEATURES], train.label)
        results[name] = score(model, validation)
        trained[name] = model
    winner = max(results, key=lambda name: results[name]["accuracy"])
    final = score(trained[winner], test)
    output = Path(__file__).parent / "initial_baseline_artifacts"
    output.mkdir(exist_ok=True)
    with (output / "baseline_model.pkl").open("wb") as handle:
        pickle.dump({
            "model": trained[winner],
            "features": MODEL_FEATURES,
            "canonical_features": ALL_FEATURES,
            "feature_bounds": {
                feature: {"low": float(train[feature].quantile(0.01)), "high": float(train[feature].quantile(0.99))}
                for feature in MODEL_FEATURES
            },
            # A binary classifier must always choose one of its two classes.
            # Keep class-specific gas-mean ranges so firmware can flag the
            # unobserved gap between them as Uncertain instead of extrapolating.
            "class_gas_mean_bounds": {
                label: {
                    "low": float(group["gas_mean"].min()),
                    "high": float(group["gas_mean"].max()),
                }
                for label, group in table.groupby("label")
            },
            "labels": ("Normal air", "Cardamom"),
            "status": "PROTOTYPE: one fresh paired session per class; not deployment validated",
        }, handle)
    (output / "baseline_report.json").write_text(json.dumps({"status": "PROTOTYPE_SESSION_01", "validation": results,
        "selected_model": winner, "chronological_test": final}, indent=2), encoding="utf-8")
    print("PROVISIONAL BASELINE ONLY — collect multi-session data before deployment.")
    print("Selected:", winner)
    print(json.dumps(final, indent=2))
    print("Saved:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
