# Cardamom Smell Detector

ESP32 + BME688 project for detecting whether the sensor is exposed to a
Cardamom box or Normal air. The ESP32 performs inference locally and can
publish the result to AWS IoT over MQTT.

> [!IMPORTANT]
> The active model is `fast_v2_1_relative_s01_prototype`. It is much safer
> against day-to-day gas-resistance drift than the old absolute-value model,
> but it currently has only one paired recording session per class. Treat it
> as a working prototype, not a production-validated model. Collect at least
> five paired sessions per class and retrain before final deployment.

## What the current version does

- Reads one BME688 sample per second.
- Calibrates a Normal-air baseline when the ESP32 starts.
- Classifies a five-sample rolling window locally on the ESP32.
- Produces only two user labels: `Cardamom` and `Normal air`.
- Uses one consistent `cardamomScore` from 0 to 100:
  - high score = Cardamom is likely;
  - low score = Normal air is likely.
- Uses hysteresis to prevent rapid label flicker:
  - Normal air changes to Cardamom at `60%` or higher;
  - Cardamom changes to Normal air at `40%` or lower;
  - between 40% and 60%, the previous label is retained.
- Publishes the label, Cardamom score, raw gas value, baseline, gas ratio and
  model version to AWS IoT when Wi-Fi and AWS are connected.

There is no `Uncertain` label in the current firmware.

## How V2.1 is different from the old model

The old model depended heavily on absolute gas resistance. BME688 resistance
changes with sensor age, warm-up, humidity, location and ambient air, so the
old model could confidently report Cardamom while the sensor was on a normal
table.

V2.1 first measures the current Normal-air baseline and then models the gas
ratio:

```text
gas ratio = current gas resistance / startup Normal-air baseline
```

This relative measurement makes the detector less dependent on the absolute
Ohm value. The rolling window was also reduced from ten samples to five. In
the recorded transition replay, V2.1 changed to Cardamom about three seconds
earlier than the previous ten-sample version.

The active firmware includes:

```text
iot/include/generated/cardamom_model_v2.h
```

The old file below is retained only for history and is **not** the active
model:

```text
iot/include/cardamom_model.h
```

Do not edit the generated V2 header manually. Retrain and run the exporter.

## System flow

```text
BME688 sensor
    -> 1 sample/second
    -> startup Normal-air baseline
    -> five-sample relative feature window
    -> Fast V2.1 classifier
    -> 40%/60% binary-label hysteresis
    -> serial output
    -> AWS IoT MQTT JSON (when connected)
```

## Project structure

```text
cardomomdetection/
|-- README.md                         This file
|-- iot/                              Main ESP32 detector firmware
|   |-- platformio.ini
|   |-- src/main.cpp                  Sensor, Wi-Fi, AWS and runtime loop
|   `-- include/
|       |-- detector_config.h         Window, warm-up and thresholds
|       |-- cardamom_features.h       Runtime feature extraction
|       |-- voc_classifier.h          Baseline, prediction and hysteresis
|       |-- generated/
|       |   `-- cardamom_model_v2.h   Active generated model
|       |-- cardamom_model.h          Old inactive model
|       |-- secrets.h.example         Safe configuration template
|       `-- secrets.h                 Local credentials; never commit
|-- data/
|   |-- raw/                          Only data used by V2 training
|   |   |-- normal_air/
|   |   `-- cardamom/
|   `-- transitions/                  Air/cardamom response recordings
|-- collect_clean_air/                Label-0 data collector firmware
|-- collect_cardamom_box/             Label-1 data collector firmware
|-- training/
|   |-- config/fast_v2.json           Training/runtime contract
|   |-- src/train_fast_v2.py          V2 trainer
|   |-- src/export_fast_v2.py         Python model -> ESP32 header
|   |-- artifacts/fast_v2/            Model and evaluation artifacts
|   `-- convert_serial_capture_to_bmerawdata.py
|-- sensor_test/                       Raw BME688 diagnostic firmware
|-- tests/replay/replay_fast_v2.py     Recorded-data replay test
`-- docs/MODEL_V2.md                   Detailed model/backend contract
```

Files directly inside `data/` are preserved legacy/source data. The V2
trainer reads only `data/raw/`, so old Mushroom data cannot enter the new
binary Cardamom-versus-Normal-air model.

## Requirements

### Hardware

- ESP32 development board (current board: ESP32 Dev Module with CP2102 USB)
- BME688 sensor connected as in the existing working wiring
- USB data cable
- 2.4 GHz Wi-Fi if AWS publishing is required
- SD card is optional; the detector and serial collection work without it

### Software

- Windows PowerShell
- Python 3
- PlatformIO
- Silicon Labs CP210x driver so the ESP32 appears as a COM port

The PlatformIO CLI installed on this machine is:

```text
C:\Users\ASUS\.platformio\penv\Scripts\pio.exe
```

## Quick start: build, upload and run the detector

### 1. Check the ESP32 COM port

```powershell
[System.IO.Ports.SerialPort]::GetPortNames()
```

The current board has normally appeared as `COM6`. Replace `COM6` in the
commands below if Windows assigns another port.

### 2. Configure Wi-Fi and AWS

If `iot\include\secrets.h` does not exist, create it from the example:

```powershell
cd C:\Users\ASUS\Documents\cardomomdetection
Copy-Item iot\include\secrets.h.example iot\include\secrets.h
```

Open `iot\include\secrets.h` and set:

- `WIFI_SSID`
- `WIFI_PASSWORD`
- `THINGNAME`
- `AWS_IOT_ENDPOINT`
- `AWS_PUBLISH_TOPIC`
- AWS root CA, device certificate and private key

The ESP32 supports 2.4 GHz Wi-Fi. Do not put real passwords, certificates or
private keys in this README, and never commit `secrets.h`.

### 3. Build the main detector

```powershell
cd C:\Users\ASUS\Documents\cardomomdetection\iot
$pio = "C:\Users\ASUS\.platformio\penv\Scripts\pio.exe"
& $pio run
```

### 4. Upload it to the ESP32

Close any existing serial monitor with `Ctrl+C`, then run:

```powershell
& $pio run -t upload --upload-port COM6
```

The main firmware uses an upload speed of 115200 because it is more reliable
with the current CP2102 connection.

### 5. Open the serial monitor

```powershell
& $pio device monitor --port COM6
```

Exit the monitor with `Ctrl+C` before the next upload.

## Correct startup and testing procedure

1. Put the sensor in ordinary Normal air, away from the Cardamom box.
2. Power or reset the ESP32.
3. Do not move the sensor during the 30-sample model warm-up.
4. The last ten warm-up readings become the Normal-air baseline.
5. Wait until the feature buffer is filled and predictions appear.
6. Confirm the result is `Normal air` with a low Cardamom score.
7. Without resetting or disconnecting power, move the sensor into the closed
   Cardamom box.
8. Allow the air around the BME688 to change. With the sensor already warm,
   the five-sample window targets a response in roughly three to five seconds,
   although physical gas exchange can take longer.
9. Cardamom is confirmed when the score reaches 60% and the label changes to
   `Cardamom`.
10. Move it back into clean air without resetting. The label returns to
    `Normal air` when the score falls to 40% or below.

> [!WARNING]
> Always boot or reset in Normal air. If the detector starts inside the
> Cardamom box, it learns Cardamom air as its Normal-air baseline and the
> results will be wrong.

Wi-Fi is not required for local classification. If Wi-Fi is unavailable, the
model must still continue producing results in the serial monitor; only AWS
publishing is unavailable.

## Understanding the output

A high `Cardamom score` means Cardamom is more likely. A low score means
Normal air is more likely. It is not a general confidence value that becomes
high for both classes.

Example Normal-air result:

```text
Class: Normal air | Cardamom score: 8.0% | Gas: 130147 Ohm
RESULT: NORMAL AIR | Cardamom score: 8.0%
```

Example Cardamom result:

```text
Class: Cardamom | Cardamom score: 82.0% | Gas: 43656 Ohm
RESULT: CARDAMOM DETECTED | Cardamom score: 82.0%
```

A score of `0%` does not mean the sensor returned zero. It means the model
currently sees very little evidence of Cardamom. The raw sensor value is shown
separately as `Gas`.

## AWS IoT/backend contract

The firmware publishes to the topic configured by `AWS_PUBLISH_TOPIC` in
`iot\include\secrets.h`.

Example payload:

```json
{
  "label": "Normal air",
  "percentage": 3,
  "cardamomScore": 3,
  "gasOhms": 158000,
  "baselineGasOhms": 150000,
  "gasRatio": 1.053,
  "modelVersion": "fast_v2_1_relative_s01_prototype",
  "inTrainingRange": false
}
```

Backend rules:

- `label` is always either `Cardamom` or `Normal air`.
- `percentage` is kept for compatibility and always means Cardamom score.
- `cardamomScore` has the same meaning as `percentage` and is the preferred UI
  field.
- A high bar must represent more Cardamom; Normal air must show a low bar.
- `gasOhms` is the current raw BME688 gas resistance.
- `baselineGasOhms` is the Normal-air baseline measured at startup.
- `gasRatio` is the relative value used to reduce absolute sensor drift.
- `modelVersion` identifies the model running on the ESP32.
- `inTrainingRange` is diagnostic metadata only and must not override `label`.

The serial monitor prints `[AWS] Published: ...` only after both Wi-Fi and AWS
IoT are connected.

## Where the new training data is stored

Only these directories are inputs to V2 training:

```text
data/raw/normal_air/normal_air_session01.bmerawdata
data/raw/cardamom/cardamom_session01.bmerawdata
```

Add future recordings with matching session numbers:

```text
data/raw/normal_air/normal_air_session02.bmerawdata
data/raw/cardamom/cardamom_session02.bmerawdata
data/raw/normal_air/normal_air_session03.bmerawdata
data/raw/cardamom/cardamom_session03.bmerawdata
```

The same session number pairs a Cardamom recording with the Normal-air
baseline recorded near it. Do not merge different days or conditions into one
file.

## Collecting a new paired dataset

Use the dedicated collector projects, not the main detector firmware:

- `collect_clean_air` always records label `0` (Normal air).
- `collect_cardamom_box` always records label `1` (Cardamom).

Each collector warms the sensor for 180 seconds, then records one sample per
second. Keep at least 180 stable recording rows after warm-up. One recording
therefore takes about six minutes: three minutes of warm-up plus three minutes
of retained data.

### A. Collect Normal air

Place the sensor in the target Normal-air environment. Then run:

```powershell
cd C:\Users\ASUS\Documents\cardomomdetection\collect_clean_air
$pio = "C:\Users\ASUS\.platformio\penv\Scripts\pio.exe"
& $pio run -t upload --upload-port COM6
& $pio device monitor --port COM6 | Tee-Object -FilePath normal_air_session02.serial.txt
```

Wait for `[RECORDING - SERIAL ONLY] Normal air` and collect at least 180
`DATA,...` rows. Stop with `Ctrl+C`.

If the collector upload disconnects at 921600, change `upload_speed` in that
collector's `platformio.ini` to `115200` and retry.

### B. Collect Cardamom

Use the same sensor and heater settings, and collect it close in time to the
Normal-air session:

```powershell
cd C:\Users\ASUS\Documents\cardomomdetection\collect_cardamom_box
$pio = "C:\Users\ASUS\.platformio\penv\Scripts\pio.exe"
& $pio run -t upload --upload-port COM6
& $pio device monitor --port COM6 | Tee-Object -FilePath cardamom_session02.serial.txt
```

Keep the BME688 exposed consistently inside the Cardamom box. Wait for the
recording stage and collect at least 180 `DATA,...` rows, then stop with
`Ctrl+C`.

An unavailable SD card is not a fatal problem. The collectors deliberately
continue in serial-only mode, and `Tee-Object` saves the `DATA,...` rows.

### C. Convert the serial captures

Run these commands from the project root:

```powershell
cd C:\Users\ASUS\Documents\cardomomdetection

python training\convert_serial_capture_to_bmerawdata.py `
  collect_clean_air\normal_air_session02.serial.txt `
  data\raw\normal_air\normal_air_session02.bmerawdata `
  --class-name normal_air --keep-last 180

python training\convert_serial_capture_to_bmerawdata.py `
  collect_cardamom_box\cardamom_session02.serial.txt `
  data\raw\cardamom\cardamom_session02.bmerawdata `
  --class-name cardamom_box --keep-last 180
```

The converter accepts both UTF-8 and the UTF-16 files commonly produced by
Windows PowerShell `Tee-Object`. It also verifies that the labels match the
selected class.

### Dataset collection target

Collect at least five independent paired sessions for each class. Include
different days, normal temperature/humidity variation and the real indoor or
outdoor environments where the detector will be used. Three sessions per
class are the absolute minimum for session-separated train, validation and
test sets; five or more are strongly preferred.

## Retrain, export and upload a new model

### 1. Install Python dependencies

```powershell
cd C:\Users\ASUS\Documents\cardomomdetection
python -m pip install -r training\requirements.txt
```

### 2. Train Fast V2

```powershell
python training\src\train_fast_v2.py
```

Training creates or updates:

```text
training/artifacts/fast_v2/model.pkl
training/artifacts/fast_v2/metrics.json
training/artifacts/fast_v2/sessions.json
```

- `model.pkl` is the Python model artifact.
- `metrics.json` contains the validation status and scores.
- `sessions.json` records which input sessions were used.

### 3. Export the model to ESP32 C++

```powershell
python training\src\export_fast_v2.py
```

This generates the active firmware header:

```text
iot/include/generated/cardamom_model_v2.h
```

### 4. Build and upload the firmware

```powershell
cd C:\Users\ASUS\Documents\cardomomdetection\iot
$pio = "C:\Users\ASUS\.platformio\penv\Scripts\pio.exe"
& $pio run
& $pio run -t upload --upload-port COM6
& $pio device monitor --port COM6
```

The model is not updated on the ESP32 until the generated header has been
exported and the `iot` firmware has been rebuilt and uploaded.

## Current model status

Current model version:

```text
fast_v2_1_relative_s01_prototype
```

Current artifact status:

```text
PROTOTYPE_NEEDS_MORE_SESSIONS
```

The saved metrics report 100% on a chronological split of the same recording
session. That result only shows the model can separate this recorded pair; it
does not prove accuracy on a new day, room, box or humidity level. Complete
session-level validation is required after more sessions are collected.

## Raw sensor test

Use `sensor_test` when you need to verify the BME688 without the model, Wi-Fi
or AWS:

```powershell
cd C:\Users\ASUS\Documents\cardomomdetection\sensor_test
$pio = "C:\Users\ASUS\.platformio\penv\Scripts\pio.exe"
& $pio run -t upload --upload-port COM6
& $pio device monitor --port COM6
```

This firmware prints temperature, humidity, pressure, gas resistance and a
rolling stability summary. Remember to upload the main `iot` project again
after finishing the raw sensor test.

## Troubleshooting

### `pio` is not recognized

Use the full executable path shown in this README:

```powershell
& "C:\Users\ASUS\.platformio\penv\Scripts\pio.exe" run
```

### COM port is busy or access is denied

Stop the serial monitor with `Ctrl+C`. Only one program can use `COM6` at a
time. Also close Arduino Serial Monitor or another PlatformIO terminal.

### No COM port appears

- Check that the USB cable supports data, not charging only.
- Reconnect the ESP32.
- Check Device Manager for `CP210x USB to UART Bridge`.
- Install or repair the Silicon Labs CP210x driver if it has a warning icon.

### `Failed to connect to ESP32` or upload stops halfway

- Close every serial monitor.
- Keep the USB cable and board still.
- Press and hold the ESP32 `BOOT` button while upload starts, then release it
  when writing begins.
- Use `upload_speed = 115200` in `platformio.ini`.
- Retry the upload.

### Wi-Fi does not connect

- Confirm the SSID and password in `iot\include\secrets.h`.
- Confirm the Wi-Fi/hotspot is turned on and visible.
- Use 2.4 GHz, not a 5-GHz-only network.
- Prefer WPA2 or WPA2/WPA3 compatibility mode over WPA3-only.
- Read the serial message: the firmware distinguishes a missing network from
  a rejected connection.

The red `Arduino.h` or `pgmspace.h` lines shown only by VS Code IntelliSense
do not necessarily mean the firmware is broken. The authoritative check is
`pio run`. Open the `iot` directory as the PlatformIO project and rebuild the
IntelliSense index if the PlatformIO build succeeds.

### Wi-Fi works but AWS does not publish

- Confirm the serial output shows both `WiFi connected` and
  `AWS IoT connected`.
- Recheck the AWS endpoint, Thing name, publish topic and certificate/key in
  `secrets.h`.
- Confirm the AWS IoT policy allows publishing to the configured topic.
- Check that certificates and the private key have not been truncated.

### Detector says Cardamom on a normal table

1. Move it to uncontaminated Normal air.
2. Reset it and leave it still through calibration.
3. Keep it powered when moving between Normal air and the Cardamom box.
4. If the false detection repeats, record a new paired session in that
   environment and retrain. Do not solve it by changing thresholds from one
   example alone.

### Detector does not immediately change after moving

The classifier uses a five-sample window, but the BME688 and the physical air
around it also need time to respond. Keep airflow and sensor placement
consistent. Do not repeatedly reset, because every reset starts a new
Normal-air calibration.

### SD card warning

The SD card is optional for the current workflow. Main classification and
serial-only collection continue without it.

## Files that control behavior

| Purpose | File |
|---|---|
| Main firmware and AWS payload | `iot/src/main.cpp` |
| Warm-up, window and thresholds | `iot/include/detector_config.h` |
| Baseline and binary hysteresis | `iot/include/voc_classifier.h` |
| Feature calculations | `iot/include/cardamom_features.h` |
| Active generated model | `iot/include/generated/cardamom_model_v2.h` |
| Model-training configuration | `training/config/fast_v2.json` |
| Wi-Fi/AWS credentials | `iot/include/secrets.h` |
| New training data | `data/raw/normal_air/` and `data/raw/cardamom/` |

Keep `training/config/fast_v2.json`, `iot/include/detector_config.h` and the
generated model contract consistent when changing window sizes or thresholds.

## Additional documentation

- `docs/MODEL_V2.md` — detector and backend field contract
- `training/TRAINING_README.md` — short V2 training notes
- `data/README.md` — dataset policy
- `sensor_test/README.md` — raw sensor diagnostic instructions

