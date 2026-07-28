# Fast V2 detector contract

## Public meaning

`percentage` always means Cardamom probability from 0 to 100.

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

- High percentage means Cardamom is likely.
- Low percentage means Normal air is likely.
- The label is always binary; there is no `Uncertain` label.
- `inTrainingRange` is diagnostic metadata and must not drive the UI label.

## Runtime behavior

- One BME688 sample is collected per second.
- The last ten warm-up samples establish a Normal-air baseline.
- Model features use gas resistance divided by that baseline, reducing daily
  and location-related sensor drift.
- V2 uses a five-sample rolling feature window instead of ten samples.
- Normal air changes to Cardamom at a score of 60 or higher.
- Cardamom changes to Normal air at a score of 40 or lower.
- The gap is hysteresis: it prevents rapid label flicker while retaining the
  previous binary label.
- Sensor warm-up still occurs after boot. Keep the device powered when fast
  response is required.
- Always boot or reset the detector in Normal air. Starting it inside the
  Cardamom box would calibrate the wrong baseline.

## Current validation status

`fast_v2_1_relative_s01_prototype` is a structural and response-time prototype. It has one
session per class, so same-session accuracy is not evidence of deployment
accuracy. Collect at least five sessions per class and retrain before calling
the model production-ready.

The recorded transition replay changed to Cardamom three samples earlier than
the previous ten-sample model (about three seconds at the configured rate).
