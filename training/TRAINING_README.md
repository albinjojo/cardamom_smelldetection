# Fast V2 training

The V2 pipeline is session-oriented. Never merge recordings from different
conditions into one file and never validate on windows from a session that was
used for training.

Every Cardamom session is normalized by the median gas resistance of its paired
Normal-air session with the same session number. This matches the runtime
startup calibration and reduces absolute sensor drift across locations.

## Data layout

```text
data/raw/
  normal_air/normal_air_session01.bmerawdata
  normal_air/normal_air_session02.bmerawdata
  cardamom/cardamom_session01.bmerawdata
  cardamom/cardamom_session02.bmerawdata
```

The original files in `data/` remain preserved for traceability.

## Train and export

Run from the project root:

```powershell
python training/src/train_fast_v2.py
python training/src/export_fast_v2.py
```

Outputs:

```text
training/artifacts/fast_v2/model.pkl
training/artifacts/fast_v2/metrics.json
training/artifacts/fast_v2/sessions.json
iot/include/generated/cardamom_model_v2.h
```

The trainer reports `PROTOTYPE_NEEDS_MORE_SESSIONS` until at least five
independent sessions exist for each class. Three sessions per class are the
minimum needed to separate training, validation and test by complete session.

## Import a serial capture

```powershell
python training/convert_serial_capture_to_bmerawdata.py `
  collect_clean_air/normal_air_session02.serial.txt `
  data/raw/normal_air/normal_air_session02.bmerawdata `
  --class-name normal_air --keep-last 180
```

For Cardamom, use `--class-name cardamom_box` and write the output under
`data/raw/cardamom/`.
