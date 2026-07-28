#pragma once

#include <Arduino.h>

namespace DetectorConfig {
constexpr uint8_t FEATURE_WINDOW_SAMPLES = 5;
constexpr uint16_t SENSOR_WARMUP_SAMPLES = 30;
constexpr uint8_t BASELINE_TAIL_SAMPLES = 10;

// The single public score is always probability of Cardamom. The two
// thresholds provide a stable binary label without an Uncertain state.
constexpr float CARDAMOM_ON_PERCENT = 60.0f;
constexpr float CARDAMOM_OFF_PERCENT = 40.0f;

constexpr uint32_t SAMPLE_INTERVAL_MS = 1000;

// Production detector firmware must not switch modes because of a stray byte
// on a noisy USB serial connection. Dedicated collector projects remain under
// collect_clean_air/ and collect_cardamom_box/.
constexpr bool ENABLE_RUNTIME_COMMANDS = false;
}  // namespace DetectorConfig
