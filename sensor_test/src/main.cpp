// Standalone BME688 hardware test. No Wi-Fi, AWS, SD card, or ML model.
#include <Arduino.h>
#include <Wire.h>
#include "bme68xLibrary.h"

constexpr uint8_t ROLLING_SAMPLES = 30;
constexpr uint32_t SAMPLE_INTERVAL_MS = 1000;

Bme68x bme;
bme68xData data;

float gasWindow[ROLLING_SAMPLES];
uint8_t windowCount = 0;
uint8_t windowPos = 0;
uint32_t lastSampleAt = 0;
uint32_t sampleNumber = 0;

void addGas(float gas) {
  gasWindow[windowPos] = gas;
  windowPos = (windowPos + 1) % ROLLING_SAMPLES;
  if (windowCount < ROLLING_SAMPLES) windowCount++;
}

void printStability() {
  if (windowCount < ROLLING_SAMPLES) {
    Serial.printf(" | Stability: collecting %u/%u", windowCount, ROLLING_SAMPLES);
    return;
  }

  float sum = 0.0f;
  float minGas = gasWindow[0];
  float maxGas = gasWindow[0];
  for (uint8_t i = 0; i < ROLLING_SAMPLES; ++i) {
    const float value = gasWindow[i];
    sum += value;
    if (value < minGas) minGas = value;
    if (value > maxGas) maxGas = value;
  }
  const float mean = sum / ROLLING_SAMPLES;
  float squaredErrorSum = 0.0f;
  for (uint8_t i = 0; i < ROLLING_SAMPLES; ++i) {
    const float difference = gasWindow[i] - mean;
    squaredErrorSum += difference * difference;
  }
  const float relativeStdPercent = sqrtf(squaredErrorSum / ROLLING_SAMPLES) / mean * 100.0f;
  const float rangePercent = (maxGas - minGas) / mean * 100.0f;

  Serial.printf(" | 30s gas mean: %.0f Ohm | variation: %.2f%% std, %.2f%% range | %s",
                mean, relativeStdPercent, rangePercent,
                relativeStdPercent <= 3.0f ? "STABLE" : "CHANGING");
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== BME688 RAW SENSOR TEST ===");
  Serial.println("No ML model / Wi-Fi / AWS is running in this firmware.");

  Wire.begin();
  bme.begin(BME68X_I2C_ADDR_HIGH, Wire);
  if (bme.checkStatus() == BME68X_ERROR) {
    bme.begin(BME68X_I2C_ADDR_LOW, Wire);
  }
  if (bme.checkStatus() == BME68X_ERROR) {
    Serial.println("ERROR: BME688 not found. Check power, GND, SDA and SCL.");
    while (true) delay(1000);
  }
  if (bme.checkStatus() == BME68X_WARNING) {
    Serial.println("WARNING: BME688 reported a warning; readings will still be printed.");
  }

  Serial.print("Sensor ID: 0x");
  Serial.println(bme.getUniqueId(), HEX);
  bme.setTPH(BME68X_OS_2X, BME68X_OS_16X, BME68X_OS_1X);
  bme.setHeaterProf(320, 150);
  Serial.println("Columns: sample | temperature | humidity | pressure | gas resistance");
}

void loop() {
  if (millis() - lastSampleAt < SAMPLE_INTERVAL_MS) return;
  lastSampleAt = millis();

  bme.setOpMode(BME68X_FORCED_MODE);
  delayMicroseconds(bme.getMeasDur());
  if (!bme.fetchData()) {
    Serial.println("READ ERROR: BME688 did not return a measurement.");
    return;
  }
  bme.getData(data);
  sampleNumber++;

  const bool plausibleGas = data.gas_resistance >= 100.0f && data.gas_resistance <= 10000000.0f;
  const bool plausibleTemp = data.temperature >= -20.0f && data.temperature <= 85.0f;
  const bool plausibleHumidity = data.humidity >= 0.0f && data.humidity <= 100.0f;
  Serial.printf("%lu | %.2f C | %.2f %%RH | %.2f hPa | %.0f Ohm%s",
                static_cast<unsigned long>(sampleNumber), data.temperature, data.humidity,
                data.pressure / 100.0f, data.gas_resistance,
                (plausibleGas && plausibleTemp && plausibleHumidity) ? "" : "  <-- OUT OF RANGE");
  addGas(data.gas_resistance);
  printStability();
  Serial.println();
}
