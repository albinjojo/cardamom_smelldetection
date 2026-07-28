"""Convert a COM6 collector capture into the BME raw-data format used for training.

The collectors write lines like:
    DATA,42,30.91,997.46,63.14,152472,0
which mean sample, temperature C, pressure hPa, humidity %, gas Ohm, label.
Only the stable final part of a recording is retained by default.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

def parse_capture(path: Path) -> list[tuple[int, float, float, float, float, int]]:
    rows: dict[int, tuple[int, float, float, float, float, int]] = {}
    raw_bytes = path.read_bytes()
    # Windows PowerShell Tee-Object commonly produces UTF-16LE; newer
    # PowerShell with -Encoding utf8 produces UTF-8. Accept both captures.
    encoding = "utf-16" if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
    for line in raw_bytes.decode(encoding, errors="replace").splitlines():
        parts = line.strip().split(",")
        if len(parts) != 7 or parts[0] != "DATA":
            continue
        try:
            number, temp, pressure, humidity, gas, label = parts[1:]
            rows[int(number)] = (
                int(number), float(temp), float(pressure), float(humidity), float(gas), int(label)
            )
        except ValueError:
            continue
    return [rows[index] for index in sorted(rows)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="serial .txt capture made with Tee-Object")
    parser.add_argument("output", type=Path, help="output .bmerawdata path")
    parser.add_argument("--class-name", choices=("normal_air", "cardamom_box"), required=True)
    parser.add_argument("--keep-last", type=int, default=180, help="stable final samples to retain")
    args = parser.parse_args()

    if args.keep_last < 10:
        raise ValueError("--keep-last must be at least 10")
    rows = parse_capture(args.input)
    if len(rows) < args.keep_last:
        raise ValueError(f"Found only {len(rows)} valid DATA rows; need {args.keep_last}")
    rows = rows[-args.keep_last :]

    expected_label = 0 if args.class_name == "normal_air" else 1
    wrong_labels = [row[0] for row in rows if row[5] != expected_label]
    if wrong_labels:
        raise ValueError(f"Wrong label in capture at sample(s): {wrong_labels[:5]}")

    columns = [
        "sensor_index", "sensor_id", "timestamp_since_poweron", "real_time_clock",
        "temperature", "pressure", "relative_humidity", "resistance_gassensor",
        "heater_profile_step_index", "scanning_enabled", "scanning_cycle_index",
        "label_tag", "error_code",
    ]
    data_block = [
        [0, 0, number * 1000, 0, temp, pressure, humidity, gas, 0, 0, 1, label, 0]
        for number, temp, pressure, humidity, gas, label in rows
    ]
    payload = {
        "configHeader": {"appVersion": "1.0.0", "boardType": "board_8"},
        "configBody": {"heaterProfile": {"temperature_c": 320, "duration_ms": 150}},
        "rawDataHeader": {
            "firmwareVersion": "serial-collector-converted-v1",
            "className": args.class_name,
            "retainedStableSamples": len(data_block),
        },
        "rawDataBody": {
            "dataColumns": [{"key": column} for column in columns],
            "dataBlock": data_block,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Converted {len(rows)} stable samples: {args.input} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
