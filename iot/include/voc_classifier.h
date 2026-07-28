// Cardamom Box classifier adapter.
// Wi-Fi, MQTT, SD logging and command handling remain in main.cpp.
#pragma once

#include <Arduino.h>
#include "cardamom_features.h"
#include "cardamom_model.h"  // Generated from the Python baseline model.

constexpr uint16_t MODEL_WARMUP_SAMPLES = 30;

class VOCClassifier {
 public:
  bool addSample(float gasResistance, float temperature, float humidity) {
    if (!warmedUp_) {
      ++warmupCounter_;
      if (warmupCounter_ >= MODEL_WARMUP_SAMPLES) {
        warmedUp_ = true;
        Serial.println("Sensor warm-up complete; filling feature window.");
      }
      return false;
    }
    window_.add(gasResistance, temperature, humidity);
    return window_.full();
  }

  int predict(uint32_t* inferenceTimeMicros = nullptr) {
    if (!window_.full()) return -1;
    float features[FEATURE_COUNT];
    window_.extract(features);
    const uint32_t started = micros();
    lastResult_ = CardamomModel::predict(features);
    inTrainingRange_ = CardamomModel::isInTrainingRange(features) &&
                       CardamomModel::isInPredictedClassGasRange(lastResult_.classIndex, features);
    const uint32_t elapsed = micros() - started;
    totalInferenceMicros_ += elapsed;
    ++predictionCount_;
    if (inferenceTimeMicros != nullptr) *inferenceTimeMicros = elapsed;
    return lastResult_.classIndex;
  }

  const char* getClassName(int classIndex) const {
    if (classIndex == 0) return CardamomModel::CLASS_ZERO;
    if (classIndex == 1) return CardamomModel::CLASS_ONE;
    return "Uncertain";
  }

  float getConfidence() const { return lastResult_.confidence * 100.0f; }
  float getCardamomPercentage() const { return (1.0f - lastResult_.probabilityClassOne) * 100.0f; }
  bool isConfident() const { return inTrainingRange_ && lastResult_.confidence >= CardamomModel::CONFIDENCE_THRESHOLD; }
  uint8_t getWarmupProgress() const { return warmedUp_ ? 100 : (warmupCounter_ * 100) / MODEL_WARMUP_SAMPLES; }
  uint8_t getBufferCount() const { return window_.count(); }

  void reset() {
    window_.clear();
    warmupCounter_ = 0;
    warmedUp_ = false;
    predictionCount_ = 0;
    totalInferenceMicros_ = 0;
    lastResult_ = {0, 0.5f, 0.0f};
    inTrainingRange_ = false;
  }

  void printStats() const {
    Serial.printf("Model: Cardamom Box / Normal Air | window %u/%u | predictions %lu | average %lu us\n",
                  window_.count(), WINDOW_SIZE, static_cast<unsigned long>(predictionCount_),
                  predictionCount_ ? static_cast<unsigned long>(totalInferenceMicros_ / predictionCount_) : 0UL);
  }

 private:
  SensorWindow window_;
  uint16_t warmupCounter_ = 0;
  bool warmedUp_ = false;
  uint32_t predictionCount_ = 0;
  uint32_t totalInferenceMicros_ = 0;
  CardamomModel::Result lastResult_ = {0, 0.5f, 0.0f};
  bool inTrainingRange_ = false;
};
