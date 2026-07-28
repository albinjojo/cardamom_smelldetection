#!/usr/bin/env python3
"""Replay terminal gas readings through the Python V2 artifact."""

from __future__ import annotations

import argparse
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "src"))
from dataset import Session  # noqa: E402
from features import extract_windows  # noqa: E402


LINE_PATTERN = re.compile(
    r"Class:\s+(Cardamom|Normal air).*?Gas:\s*([0-9]+(?:\.[0-9]+)?)\s*Ohm",
    re.IGNORECASE,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("serial_log", type=Path)
    args = parser.parse_args()
    text = args.serial_log.read_text(encoding="utf-8", errors="replace")
    readings = [(match.group(1), float(match.group(2))) for match in LINE_PATTERN.finditer(text)]
    if not readings:
        raise ValueError("No classification gas readings found in serial log")

    with (ROOT / "training" / "artifacts" / "fast_v2" / "model.pkl").open("rb") as handle:
        bundle = pickle.load(handle)
    model = bundle["model"]
    window_size = int(bundle["window_size"])
    # Classification lines begin after warm-up. Their initial stable Normal-air
    # section is the replay equivalent of the runtime startup baseline.
    baseline_candidates = [gas for label, gas in readings[:30] if label.lower() == "normal air"]
    if len(baseline_candidates) < 5:
        raise ValueError("Replay needs at least five initial Normal-air readings")
    baseline = float(np.median(baseline_candidates))
    frame = pd.DataFrame({
        "time": np.arange(len(readings), dtype=float) * 1000.0,
        "gas": [reading[1] / baseline for reading in readings],
        "temperature": np.zeros(len(readings)),
        "humidity": np.zeros(len(readings)),
    })
    session = Session("Replay", "serial_replay", args.serial_log, frame)
    windows = extract_windows(session, window_size, 1)
    classes = tuple(model.named_steps["model"].classes_)
    cardamom_column = classes.index("Cardamom")
    scores = model.predict_proba(windows.loc[:, bundle["features"]])[:, cardamom_column] * 100.0

    decision = None
    switches: list[tuple[int, str, float, float]] = []
    for index, score in enumerate(scores, start=window_size - 1):
        if decision is None:
            decision = "Cardamom" if score >= 50.0 else "Normal air"
        elif decision == "Normal air" and score >= 60.0:
            decision = "Cardamom"
            switches.append((index, decision, score, readings[index][1]))
        elif decision == "Cardamom" and score <= 40.0:
            decision = "Normal air"
            switches.append((index, decision, score, readings[index][1]))

    old_transition = next((index for index, reading in enumerate(readings) if reading[0].lower() == "cardamom"), None)
    new_transition = next((item for item in switches if item[1] == "Cardamom"), None)
    print(f"Readings: {len(readings)} | V2 window: {window_size} samples | baseline: {baseline:.0f} Ohm")
    print("Old firmware first Cardamom index:", old_transition)
    if new_transition:
        index, label, score, gas = new_transition
        print(f"V2 first {label} index: {index} | score: {score:.1f}% | gas: {gas:.0f} Ohm")
        if old_transition is not None:
            print("V2 switch improvement:", old_transition - index, "samples")
    else:
        print("V2 did not switch to Cardamom in this replay")
    print("All V2 switches:", switches)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
