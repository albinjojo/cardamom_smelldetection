#pragma once

#include <Arduino.h>
#include <math.h>
#include "detector_config.h"

constexpr uint8_t WINDOW_SIZE = DetectorConfig::FEATURE_WINDOW_SAMPLES;
constexpr uint8_t FEATURE_COUNT = 14;

class SensorWindow {
 public:
  void add(float gas, float temperature, float humidity) {
    gas_[head_] = gas;
    temperature_[head_] = temperature;
    humidity_[head_] = humidity;
    head_ = (head_ + 1) % WINDOW_SIZE;
    if (count_ < WINDOW_SIZE) ++count_;
  }

  bool full() const { return count_ == WINDOW_SIZE; }
  uint8_t count() const { return count_; }
  void clear() { head_ = 0; count_ = 0; }

  void extract(float* output) const {
    float gas[WINDOW_SIZE], temperature[WINDOW_SIZE], humidity[WINDOW_SIZE];
    for (uint8_t i = 0; i < WINDOW_SIZE; ++i) {
      const uint8_t source = (head_ + i) % WINDOW_SIZE;
      gas[i] = gas_[source];
      temperature[i] = temperature_[source];
      humidity[i] = humidity_[source];
    }
    const float gasMean = mean(gas);
    const float gasStd = standardDeviation(gas, gasMean);
    const float minimum = min(gas);
    const float maximum = max(gas);
    output[0] = gasMean;
    output[1] = median(gas);
    output[2] = gasStd;
    output[3] = minimum;
    output[4] = maximum;
    output[5] = maximum - minimum;
    output[6] = gasMean == 0.0f ? 0.0f : gasStd / gasMean;
    output[7] = skewness(gas, gasMean, gasStd);
    output[8] = kurtosis(gas, gasMean, gasStd);
    output[9] = linearSlope(gas);
    output[10] = mean(temperature);
    output[11] = standardDeviation(temperature, output[10]);
    output[12] = mean(humidity);
    output[13] = standardDeviation(humidity, output[12]);
  }

 private:
  float gas_[WINDOW_SIZE]{};
  float temperature_[WINDOW_SIZE]{};
  float humidity_[WINDOW_SIZE]{};
  uint8_t head_ = 0;
  uint8_t count_ = 0;

  static float mean(const float* values) {
    float total = 0.0f;
    for (uint8_t i = 0; i < WINDOW_SIZE; ++i) total += values[i];
    return total / WINDOW_SIZE;
  }

  static float standardDeviation(const float* values, float average) {
    float total = 0.0f;
    for (uint8_t i = 0; i < WINDOW_SIZE; ++i) {
      const float difference = values[i] - average;
      total += difference * difference;
    }
    return sqrtf(total / WINDOW_SIZE);
  }

  static float min(const float* values) {
    float result = values[0];
    for (uint8_t i = 1; i < WINDOW_SIZE; ++i) if (values[i] < result) result = values[i];
    return result;
  }

  static float max(const float* values) {
    float result = values[0];
    for (uint8_t i = 1; i < WINDOW_SIZE; ++i) if (values[i] > result) result = values[i];
    return result;
  }

  static float median(const float* values) {
    float copy[WINDOW_SIZE];
    for (uint8_t i = 0; i < WINDOW_SIZE; ++i) copy[i] = values[i];
    for (uint8_t i = 1; i < WINDOW_SIZE; ++i) {
      const float item = copy[i];
      int8_t j = i - 1;
      while (j >= 0 && copy[j] > item) { copy[j + 1] = copy[j]; --j; }
      copy[j + 1] = item;
    }
    if (WINDOW_SIZE % 2 == 1) return copy[WINDOW_SIZE / 2];
    return (copy[WINDOW_SIZE / 2 - 1] + copy[WINDOW_SIZE / 2]) * 0.5f;
  }

  static float skewness(const float* values, float average, float deviation) {
    if (deviation == 0.0f) return 0.0f;
    float total = 0.0f;
    for (uint8_t i = 0; i < WINDOW_SIZE; ++i) {
      const float z = (values[i] - average) / deviation;
      total += z * z * z;
    }
    return total / WINDOW_SIZE;
  }

  static float kurtosis(const float* values, float average, float deviation) {
    if (deviation == 0.0f) return 0.0f;
    float total = 0.0f;
    for (uint8_t i = 0; i < WINDOW_SIZE; ++i) {
      const float z = (values[i] - average) / deviation;
      total += z * z * z * z;
    }
    return total / WINDOW_SIZE - 3.0f;
  }

  static float linearSlope(const float* values) {
    float sumX = 0.0f, sumXX = 0.0f, sumY = 0.0f, sumXY = 0.0f;
    for (uint8_t i = 0; i < WINDOW_SIZE; ++i) {
      sumX += i;
      sumXX += i * i;
      sumY += values[i];
      sumXY += i * values[i];
    }
    const float denominator = WINDOW_SIZE * sumXX - sumX * sumX;
    return denominator == 0.0f ? 0.0f : (WINDOW_SIZE * sumXY - sumX * sumY) / denominator;
  }
};
