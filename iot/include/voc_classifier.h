// Cardamom Box classifier adapter.
// Wi-Fi, MQTT, SD logging and command handling remain in main.cpp.
#pragma once

#include <Arduino.h>
#include "cardamom_features.h"
#include "detector_config.h"
#include "generated/cardamom_model_v2.h"

constexpr uint16_t MODEL_WARMUP_SAMPLES = DetectorConfig::SENSOR_WARMUP_SAMPLES;
static_assert(WINDOW_SIZE == CardamomModelV2::TRAINED_WINDOW_SIZE,
              "Feature window must match the window used to train the model");
static_assert(DetectorConfig::BASELINE_TAIL_SAMPLES > 0 &&
              DetectorConfig::BASELINE_TAIL_SAMPLES <= MODEL_WARMUP_SAMPLES,
              "Baseline tail must fit inside warm-up");

class VOCClassifier {
 public:
  bool addSample(float gasResistance, float temperature, float humidity) {
    if (!warmedUp_) {
      baselineTail_[warmupCounter_ % DetectorConfig::BASELINE_TAIL_SAMPLES] = gasResistance;
      ++warmupCounter_;
      if (warmupCounter_ >= MODEL_WARMUP_SAMPLES) {
        baselineGasOhms_ = baselineMedian();
        warmedUp_ = true;
        Serial.print("Sensor warm-up complete; Normal-air baseline: ");
        Serial.print(baselineGasOhms_, 0);
        Serial.println(" Ohm. Filling feature window.");
      }
      return false;
    }
    if (baselineGasOhms_ <= 0.0f) return false;
    lastGasRatio_ = gasResistance / baselineGasOhms_;
    window_.add(lastGasRatio_, temperature, humidity);
    return window_.full();
  }

  int predict(uint32_t* inferenceTimeMicros = nullptr) {
    if (!window_.full()) return -1;
    float features[FEATURE_COUNT];
    window_.extract(features);
    const uint32_t started = micros();
    lastResult_ = CardamomModelV2::predict(features);
    const float cardamomPercent = lastResult_.cardamomProbability * 100.0f;
    const uint8_t cardamomClass = CardamomModelV2::CARDAMOM_CLASS_INDEX;
    const uint8_t normalAirClass = cardamomClass == 0 ? 1 : 0;
    if (!decisionInitialized_) {
      decisionClassIndex_ = cardamomPercent >= DetectorConfig::CARDAMOM_ON_PERCENT
                                ? cardamomClass : normalAirClass;
      decisionInitialized_ = true;
    } else if (decisionClassIndex_ == normalAirClass &&
               cardamomPercent >= DetectorConfig::CARDAMOM_ON_PERCENT) {
      decisionClassIndex_ = cardamomClass;
    } else if (decisionClassIndex_ == cardamomClass &&
               cardamomPercent <= DetectorConfig::CARDAMOM_OFF_PERCENT) {
      decisionClassIndex_ = normalAirClass;
    }
    const uint32_t elapsed = micros() - started;
    totalInferenceMicros_ += elapsed;
    ++predictionCount_;
    if (inferenceTimeMicros != nullptr) *inferenceTimeMicros = elapsed;
    return decisionClassIndex_;
  }

  const char* getClassName(int classIndex) const {
    if (classIndex == 0) return CardamomModelV2::CLASS_ZERO;
    if (classIndex == 1) return CardamomModelV2::CLASS_ONE;
    return "Normal air";
  }

  float getWinningClassConfidence() const { return lastResult_.winningClassConfidence * 100.0f; }
  float getCardamomPercentage() const { return lastResult_.cardamomProbability * 100.0f; }
  bool isInTrainingRange() const { return lastResult_.inTrainingRange; }
  float getBaselineGasOhms() const { return baselineGasOhms_; }
  float getLastGasRatio() const { return lastGasRatio_; }
  uint8_t getWarmupProgress() const { return warmedUp_ ? 100 : (warmupCounter_ * 100) / MODEL_WARMUP_SAMPLES; }
  uint8_t getBufferCount() const { return window_.count(); }

  void reset() {
    window_.clear();
    warmupCounter_ = 0;
    warmedUp_ = false;
    baselineGasOhms_ = 0.0f;
    lastGasRatio_ = 1.0f;
    predictionCount_ = 0;
    totalInferenceMicros_ = 0;
    lastResult_ = {0, 0.5f, 0.5f, false};
    decisionClassIndex_ = 0;
    decisionInitialized_ = false;
  }

  void printStats() const {
    Serial.printf("Model: %s | baseline %.0f Ohm | window %u/%u | predictions %lu | average %lu us\n",
                  CardamomModelV2::MODEL_VERSION, baselineGasOhms_, window_.count(), WINDOW_SIZE,
                  static_cast<unsigned long>(predictionCount_),
                  predictionCount_ ? static_cast<unsigned long>(totalInferenceMicros_ / predictionCount_) : 0UL);
  }

 private:
  float baselineMedian() const {
    float copy[DetectorConfig::BASELINE_TAIL_SAMPLES];
    for (uint8_t i = 0; i < DetectorConfig::BASELINE_TAIL_SAMPLES; ++i) copy[i] = baselineTail_[i];
    for (uint8_t i = 1; i < DetectorConfig::BASELINE_TAIL_SAMPLES; ++i) {
      const float item = copy[i];
      int8_t j = i - 1;
      while (j >= 0 && copy[j] > item) { copy[j + 1] = copy[j]; --j; }
      copy[j + 1] = item;
    }
    if (DetectorConfig::BASELINE_TAIL_SAMPLES % 2 == 1) {
      return copy[DetectorConfig::BASELINE_TAIL_SAMPLES / 2];
    }
    return (copy[DetectorConfig::BASELINE_TAIL_SAMPLES / 2 - 1] +
            copy[DetectorConfig::BASELINE_TAIL_SAMPLES / 2]) * 0.5f;
  }

  SensorWindow window_;
  float baselineTail_[DetectorConfig::BASELINE_TAIL_SAMPLES]{};
  float baselineGasOhms_ = 0.0f;
  float lastGasRatio_ = 1.0f;
  uint16_t warmupCounter_ = 0;
  bool warmedUp_ = false;
  uint32_t predictionCount_ = 0;
  uint32_t totalInferenceMicros_ = 0;
  CardamomModelV2::Result lastResult_ = {0, 0.5f, 0.5f, false};
  uint8_t decisionClassIndex_ = 0;
  bool decisionInitialized_ = false;
};
