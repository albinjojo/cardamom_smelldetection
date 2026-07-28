#!/usr/bin/env python3
"""Train the fast V2 binary detector with explicit session-level metadata."""

from __future__ import annotations

import json
import pickle
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset import Session, discover_sessions
from features import ALL_FEATURES, extract_windows


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "training" / "config" / "fast_v2.json"
RAW_ROOT = ROOT / "data" / "raw"
ARTIFACT_DIR = ROOT / "training" / "artifacts" / "fast_v2"


def pairing_key(session_id: str) -> str:
    match = re.search(r"session[_-]?(\d+)", session_id, re.IGNORECASE)
    if not match:
        raise ValueError(f"Session filename needs a numeric session id: {session_id}")
    return str(int(match.group(1)))


def normalize_to_paired_air(sessions: list[Session]) -> tuple[list[Session], dict[str, float]]:
    normal_baselines = {
        pairing_key(session.session_id): float(session.samples.gas.median())
        for session in sessions if session.label == "Normal air"
    }
    normalized: list[Session] = []
    for session in sessions:
        key = pairing_key(session.session_id)
        if key not in normal_baselines:
            raise ValueError(f"No paired Normal-air session for {session.session_id}")
        baseline = normal_baselines[key]
        frame = session.samples.copy()
        frame["gas"] = frame.gas / baseline
        normalized.append(Session(session.label, session.session_id, session.path, frame))
    return normalized, normal_baselines


def chronological_prototype_split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fallback used only while there is one session per class.

    Windows crossing a split boundary are discarded. The report is always
    marked prototype because this cannot estimate new-session performance.
    """
    parts: list[list[pd.DataFrame]] = [[], [], []]
    for _, group in table.groupby("session_id", sort=False):
        maximum_end = int(group.window_end.max()) + 1
        first, second = int(maximum_end * 0.60), int(maximum_end * 0.80)
        parts[0].append(group[group.window_end < first])
        parts[1].append(group[(group.window_start >= first) & (group.window_end < second)])
        parts[2].append(group[group.window_start >= second])
    return tuple(pd.concat(part, ignore_index=True) for part in parts)


def session_split(table: pd.DataFrame, sessions: list[Session]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    by_label: dict[str, list[str]] = {}
    for session in sessions:
        by_label.setdefault(session.label, []).append(session.session_id)
    train_ids, validation_ids, test_ids = set(), set(), set()
    for session_ids in by_label.values():
        ordered = sorted(session_ids)
        test_ids.add(ordered[-1])
        validation_ids.add(ordered[-2])
        train_ids.update(ordered[:-2])
    return (
        table[table.session_id.isin(train_ids)].copy(),
        table[table.session_id.isin(validation_ids)].copy(),
        table[table.session_id.isin(test_ids)].copy(),
    )


def metrics(model: Pipeline, table: pd.DataFrame, model_features: list[str]) -> dict[str, object]:
    truth = table.label
    predicted = model.predict(table.loc[:, model_features])
    probabilities = model.predict_proba(table.loc[:, model_features])
    labels = ["Normal air", "Cardamom"]
    return {
        "samples": int(len(table)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "log_loss": float(log_loss(truth, probabilities, labels=list(model.named_steps["model"].classes_))),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
        "report": classification_report(truth, predicted, labels=labels, output_dict=True, zero_division=0),
    }


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw_sessions = discover_sessions(RAW_ROOT)
    sessions, normal_baselines = normalize_to_paired_air(raw_sessions)
    counts = Counter(session.label for session in sessions)
    missing = [label for label in ("Cardamom", "Normal air") if counts[label] == 0]
    if missing:
        raise FileNotFoundError("Missing V2 raw sessions for: " + ", ".join(missing))

    window_size = int(config["window_size"])
    step = int(config["training_step"])
    model_features = list(config["model_features"])
    unknown_features = sorted(set(model_features) - set(ALL_FEATURES))
    if unknown_features:
        raise ValueError("Unknown model features: " + ", ".join(unknown_features))

    table = pd.concat(
        [extract_windows(session, window_size, step) for session in sessions],
        ignore_index=True,
    )
    minimum = int(config["minimum_sessions_per_class"])
    enough_for_session_validation = all(counts[label] >= 3 for label in ("Cardamom", "Normal air"))
    deployment_ready = all(counts[label] >= minimum for label in ("Cardamom", "Normal air"))
    if enough_for_session_validation:
        train, validation, test = session_split(table, sessions)
        validation_method = "held-out complete sessions"
    else:
        train, validation, test = chronological_prototype_split(table)
        validation_method = "chronological same-session prototype; NOT deployment validation"

    candidate = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)),
    ])
    candidate.fit(train.loc[:, model_features], train.label)
    validation_metrics = metrics(candidate, validation, model_features)
    test_metrics = metrics(candidate, test, model_features)

    # Refit the deployment artifact on all available stable windows after the
    # evaluation report is frozen. New sessions are still required before this
    # prototype can be called production-ready.
    deployment_model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)),
    ])
    deployment_model.fit(table.loc[:, model_features], table.label)
    feature_bounds = {
        feature: {"low": float(table[feature].quantile(0.005)), "high": float(table[feature].quantile(0.995))}
        for feature in model_features
    }
    class_gas_bounds = {
        label: {"low": float(group.gas_mean.min()), "high": float(group.gas_mean.max())}
        for label, group in table.groupby("label")
    }
    status = "DEPLOYMENT_CANDIDATE" if deployment_ready else "PROTOTYPE_NEEDS_MORE_SESSIONS"
    report = {
        "model_version": config["model_version"],
        "status": status,
        "validation_method": validation_method,
        "session_counts": dict(counts),
        "window_size": window_size,
        "training_step": step,
        "model_features": model_features,
        "gas_normalization": config["gas_normalization"],
        "paired_normal_baselines_ohms": normal_baselines,
        "validation": validation_metrics,
        "test": test_metrics,
        "warning": None if deployment_ready else f"Collect at least {minimum} independent sessions per class.",
    }
    bundle = {
        "model": deployment_model,
        "features": tuple(model_features),
        "canonical_features": ALL_FEATURES,
        "feature_bounds": feature_bounds,
        "class_gas_mean_bounds": class_gas_bounds,
        "window_size": window_size,
        "model_version": config["model_version"],
        "status": status,
        "labels": ("Normal air", "Cardamom"),
        "gas_normalization": config["gas_normalization"],
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with (ARTIFACT_DIR / "model.pkl").open("wb") as handle:
        pickle.dump(bundle, handle)
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (ARTIFACT_DIR / "sessions.json").write_text(json.dumps([
        {"label": session.label, "session_id": session.session_id, "path": str(session.path.relative_to(ROOT)),
         "samples": int(len(session.samples)), "pairedNormalBaselineOhms": normal_baselines[pairing_key(session.session_id)]}
        for session in raw_sessions
    ], indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Saved:", ARTIFACT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
