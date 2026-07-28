# Dataset policy

- `raw/normal_air/` contains one file per independent Normal-air recording.
- `raw/cardamom/` contains one file per independent Cardamom-box recording.
- `transitions/` contains Air-to-Cardamom and Cardamom-to-Air response tests.
- Files directly under `data/` are preserved legacy/source files. V2 training
  reads only `data/raw/`, so old Mushroom data cannot enter the binary model.

Use the same ESP32, BME688 heater settings and one-second sampling interval for
every V2 session. Record at least 180 stable samples after warm-up. Collect
paired Normal-air and Cardamom sessions close together in time, then repeat on
different days and under different humidity conditions.
