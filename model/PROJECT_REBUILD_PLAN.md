# Cardamom Smell Detector — Rebuild Plan

## Target outcome

Build a reproducible edge-AI prototype that classifies a controlled BME688 exposure as **Air**, **Cardamom**, **Mushroom**, or **Uncertain**.  The system must not treat a single gas-resistance threshold as a chemical identification.

## System architecture

```text
BME688 (fixed heater profile)
  -> ESP32 logger (timestamp, session ID, label, gas, temperature, humidity)
  -> SD-card recordings, one file per labelled session
  -> Python validation and session-aware model training
  -> generated C++ model + feature/scaler metadata
  -> ESP32 inference (warm-up -> feature window -> model -> confidence gate -> smoothing)
```

## Non-negotiable rules

1. Use the same BME688 heater profile, sampling interval, and feature window while collecting and deploying.
2. Keep complete recording sessions together.  Do not random-split overlapping windows.
3. Apply any augmentation only to training sessions.
4. Treat low-confidence or out-of-range observations as `Uncertain`.
5. Never commit Wi-Fi or cloud credentials.  Keep local secrets in an ignored file.

## Project milestones

### 1. Clean baseline

- One PlatformIO target, confirmed against the physical board.
- No committed `.pio/`, `.venv/`, generated model, or real credentials.
- Repeatable Python dependencies declared in `requirements.txt`.

### 2. Reliable data capture

- NTP or DS3231-based timestamps.
- One recording file per class/session, not one file with labels changed arbitrarily.
- Session metadata: class, session ID, sample batch, location, distance, date, and notes.
- Sensor warm-up excluded from recording/training.

### 3. Honest modelling

- Classes: `Air`, `Cardamom`, `Mushroom`.
- Features: ten gas-window statistics plus temperature/humidity summary features.
- Train with sessions 1–2; tune with session 3; evaluate once on session 4.
- Report per-class precision, recall, confusion matrix, and rejection rate.

### 4. Embedded deployment

- Generated C++ feature metadata, scaler, class list, and tree model from a single training run.
- Firmware checks model metadata at build time.
- `Uncertain` under a confidence threshold or outside the training feature range.
- Smooth the last five model decisions before reporting/publishing.

### 5. Acceptance test

- Python exported-model parity test.
- ESP32 feature-vector parity test against a saved fixture.
- At least 20 blind physical trials over multiple days, with results recorded.

## Data-collection protocol

For each class, record four 15-minute sessions on separate days/conditions.  Keep sensor distance, sample mass, enclosure, and exposure time consistent.  Use session 1–2 for training, 3 for tuning, and 4 only for the final result.

## Success criteria

- Session-held-out test accuracy: at least 90%.
- No class has recall below 85%.
- At least 90% of confident live predictions are correct in blind trials.
- `Uncertain` is preferred over a confident wrong classification.
