# BME688 raw hardware test

This is intentionally separate from the cardamom detector. It contains no model, Wi-Fi credentials, AWS connection, or SD-card logger.

## Upload and monitor

From this folder:

```powershell
& "C:\Users\ASUS\.platformio\penv\Scripts\pio.exe" run -t upload --upload-port COM6
& "C:\Users\ASUS\.platformio\penv\Scripts\pio.exe" device monitor --port COM6
```

It prints one raw reading per second and, after 30 readings, a rolling gas-resistance stability statistic. Put the sensor in still normal air for two minutes. A working sensor should give plausible temperature/humidity values and gas values that settle rather than jumping randomly or generating read errors.

This test cannot tell whether air contains cardamom. It only verifies the BME688 communications and that the raw measurements are physically plausible and stable.
