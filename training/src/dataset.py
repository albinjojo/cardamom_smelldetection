"""Load session-oriented BME688 recordings for the V2 trainer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Session:
    label: str
    session_id: str
    path: Path
    samples: pd.DataFrame


CLASS_DIRECTORIES = {
    "Cardamom": "cardamom",
    "Normal air": "normal_air",
}


def load_bme_session(path: Path, label: str) -> Session:
    with path.open(encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    rows = payload["rawDataBody"]["dataBlock"]
    frame = pd.DataFrame({
        "time": [row[2] for row in rows],
        "temperature": [row[4] for row in rows],
        "humidity": [row[6] for row in rows],
        "gas": [row[7] for row in rows],
    }).apply(pd.to_numeric, errors="coerce").dropna()
    frame = frame[(frame.gas > 0) & (frame.gas < 6_000_000)].copy()
    if len(frame) < 5:
        raise ValueError(f"Not enough valid samples in {path}")

    # All V2 inference runs at one sample per second. Interpolation handles an
    # occasional missing serial line without changing session identity.
    regular_time = np.arange(frame.time.iloc[0], frame.time.iloc[-1] + 1, 1000.0)
    regular = pd.DataFrame({"time": regular_time})
    for column in ("gas", "temperature", "humidity"):
        regular[column] = np.interp(regular_time, frame.time.to_numpy(float), frame[column].to_numpy(float))
    return Session(label=label, session_id=path.stem, path=path, samples=regular)


def discover_sessions(raw_root: Path) -> list[Session]:
    sessions: list[Session] = []
    for label, directory in CLASS_DIRECTORIES.items():
        for path in sorted((raw_root / directory).glob("*.bmerawdata")):
            sessions.append(load_bme_session(path, label))
    return sessions
