// Dedicated BME688 collection firmware.  It writes only one fixed class to SD.
// COLLECTION_LABEL=0: normal air; COLLECTION_LABEL=1: cardamom in box.
#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include <SdFat.h>
#include "bme68xLibrary.h"

#ifndef COLLECTION_LABEL
#define COLLECTION_LABEL 0
#endif

constexpr int SD_CS_PIN = 5;
constexpr int SD_MOSI_PIN = 23;
constexpr int SD_MISO_PIN = 19;
constexpr int SD_SCK_PIN = 18;
// The live sensor test showed that resistance can still drift after one minute
// following a reset.  Do not label that conditioning phase as training data.
constexpr uint16_t WARMUP_SAMPLES = 180;
constexpr uint8_t SYNC_EVERY_SAMPLES = 10;

#if COLLECTION_LABEL == 0
constexpr const char* SESSION_PREFIX = "normal_air";
constexpr const char* CLASS_NAME = "Normal air";
#else
constexpr const char* SESSION_PREFIX = "cardamom_box";
constexpr const char* CLASS_NAME = "Cardamom box";
#endif

Bme68x bme;
SdFat sd;
SdFile logFile;
char fileName[48];
uint64_t sensorId = 0;
uint32_t dataPosition = 0;
uint32_t warmupCount = 0;
uint32_t recordingCount = 0;
String pendingRows;
bool sdCardAvailable = false;

bool createSessionFile() {
  for (uint8_t session = 1; session <= 99; ++session) {
    snprintf(fileName, sizeof(fileName), "%s_session%02u.bmerawdata", SESSION_PREFIX, session);
    if (!sd.exists(fileName)) break;
    if (session == 99) return false;
  }
  if (!logFile.open(fileName, O_WRONLY | O_CREAT | O_TRUNC)) return false;

  // BME AI Studio-compatible raw-data structure used by the training scripts.
  logFile.println("{");
  logFile.println("\t\"configHeader\": {\"appVersion\": \"1.0.0\", \"boardType\": \"board_8\"},");
  logFile.println("\t\"configBody\": {\"heaterProfiles\": [{\"id\": \"heater_320\", \"timeBase\": 1, \"temperatureTimeVectors\": [[320,150]]}]},");
  logFile.print("\t\"rawDataHeader\": {\"firmwareVersion\": \"cardamom-collector-v1\", \"boardId\": \"");
  logFile.print(static_cast<uint32_t>(sensorId), HEX);
  logFile.print("\", \"className\": \"");
  logFile.print(CLASS_NAME);
  logFile.println("\"},");
  logFile.println("\t\"rawDataBody\": {");
  logFile.println("\t\t\"dataColumns\": [");
  logFile.println("\t\t\t{\"key\": \"sensor_index\"}, {\"key\": \"sensor_id\"}, {\"key\": \"timestamp_since_poweron\"}, {\"key\": \"real_time_clock\"},");
  logFile.println("\t\t\t{\"key\": \"temperature\"}, {\"key\": \"pressure\"}, {\"key\": \"relative_humidity\"}, {\"key\": \"resistance_gassensor\"},");
  logFile.println("\t\t\t{\"key\": \"heater_profile_step_index\"}, {\"key\": \"scanning_enabled\"}, {\"key\": \"scanning_cycle_index\"}, {\"key\": \"label_tag\"}, {\"key\": \"error_code\"}],");
  logFile.println("\t\t\"dataBlock\": [");
  dataPosition = logFile.curPosition();
  logFile.println("\t\t]\n\t}\n}");
  logFile.close();
  return true;
}

bool syncRows() {
  if (pendingRows.isEmpty()) return true;
  if (!logFile.open(fileName, O_RDWR)) return false;
  if (!logFile.seekSet(dataPosition)) { logFile.close(); return false; }
  logFile.print(pendingRows);
  dataPosition = logFile.curPosition();
  logFile.println("\n\t\t]\n\t}\n}");
  logFile.close();
  pendingRows = "";
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.printf("\n=== %s DATA COLLECTOR ===\n", CLASS_NAME);
  Serial.printf("Fixed label: %d | Warmup: %u seconds\n", COLLECTION_LABEL, WARMUP_SAMPLES);

  Wire.begin();
  bme.begin(BME68X_I2C_ADDR_HIGH, Wire);
  if (bme.checkStatus() == BME68X_ERROR) bme.begin(BME68X_I2C_ADDR_LOW, Wire);
  if (bme.checkStatus() == BME68X_ERROR) {
    Serial.println("ERROR: BME688 not found.");
    while (true) delay(1000);
  }
  sensorId = bme.getUniqueId();
  bme.setTPH(BME68X_OS_2X, BME68X_OS_16X, BME68X_OS_1X);
  bme.setHeaterProf(320, 150);

  SPI.begin(SD_SCK_PIN, SD_MISO_PIN, SD_MOSI_PIN, SD_CS_PIN);
  if (!sd.begin(SD_CS_PIN, SD_SCK_MHZ(4))) {
    // Match the old firmware: sensor collection must still work without SD.
    Serial.println("WARNING: SD unavailable — continuing with serial-only collection.");
    Serial.println("Capture the DATA,... lines from COM6; no SD file will be created.");
  } else {
    sdCardAvailable = true;
    Serial.println("SD card ready. Do not remove power until a [SYNCED] message.");
  }
}

void loop() {
  bme.setOpMode(BME68X_FORCED_MODE);
  delayMicroseconds(bme.getMeasDur());
  bme68xData data;
  if (!bme.fetchData()) {
    Serial.println("READ ERROR");
    delay(1000);
    return;
  }
  bme.getData(data);

  if (warmupCount < WARMUP_SAMPLES) {
    warmupCount++;
    Serial.printf("[Warmup %lu/%u] Gas: %.0f Ohm\n", static_cast<unsigned long>(warmupCount), WARMUP_SAMPLES, data.gas_resistance);
    if (warmupCount == WARMUP_SAMPLES) {
      if (sdCardAvailable && !createSessionFile()) {
        Serial.println("ERROR: could not create a new session file.");
        while (true) delay(1000);
      }
      if (sdCardAvailable) {
        Serial.printf("[RECORDING] %s — file: %s\n", CLASS_NAME, fileName);
      } else {
        Serial.printf("[RECORDING — SERIAL ONLY] %s\n", CLASS_NAME);
      }
    }
    delay(1000);
    return;
  }

  recordingCount++;
  if (!sdCardAvailable) {
    Serial.printf("DATA,%lu,%.2f,%.2f,%.2f,%.0f,%d\n",
                  static_cast<unsigned long>(recordingCount), data.temperature,
                  data.pressure / 100.0f, data.humidity, data.gas_resistance, COLLECTION_LABEL);
    delay(1000);
    return;
  }
  if (recordingCount > 1) pendingRows += ",\n";
  pendingRows += "\t\t\t[0,";
  pendingRows += String(static_cast<uint32_t>(sensorId));
  pendingRows += "," + String(millis()) + ",0,";
  pendingRows += String(data.temperature, 2) + "," + String(data.pressure / 100.0f, 2) + ",";
  pendingRows += String(data.humidity, 2) + "," + String(data.gas_resistance, 2);
  pendingRows += ",0,0,1," + String(COLLECTION_LABEL) + ",0]";

  Serial.printf("%lu | %.2f C | %.2f %%RH | %.0f Ohm | L%d\n", static_cast<unsigned long>(recordingCount), data.temperature, data.humidity, data.gas_resistance, COLLECTION_LABEL);
  if (recordingCount % SYNC_EVERY_SAMPLES == 0) {
    if (syncRows()) Serial.println("[SYNCED TO SD]");
    else Serial.println("ERROR: SD write failed");
  }
  delay(1000);
}
