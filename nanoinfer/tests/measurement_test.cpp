// Measurement records (docs/SPEC.md §6.7): the CUDA-free part, built and tested by CI.
#include "nanoinfer/measure/measurement.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace nanoinfer::measure;

std::vector<std::string> fixture_lines() {
  std::ifstream in(std::string(EDGEEXIT_TEST_DATA_DIR) + "/measurements.jsonl");
  std::vector<std::string> out;
  for (std::string line; std::getline(in, line);) out.push_back(line);
  return out;
}

TEST(ClocksEventReasonNames, NamesEachSetBitInBitOrder) {
  EXPECT_EQ(clocks_event_reason_names(0), std::vector<std::string>{});
  EXPECT_EQ(clocks_event_reason_names(0x1 | 0x4 | 0x40),
            (std::vector<std::string>{"gpu_idle", "sw_power_cap", "hw_thermal_slowdown"}));
  EXPECT_EQ(clocks_event_reason_names(0x1ff),
            (std::vector<std::string>{"gpu_idle", "applications_clocks_setting", "sw_power_cap",
                                      "hw_slowdown", "sync_boost", "sw_thermal_slowdown",
                                      "hw_thermal_slowdown", "hw_power_brake_slowdown",
                                      "display_clock_setting"}));
}

TEST(ClocksEventReasonNames, WritesABitNvmlAddsLaterInHexadecimal) {
  EXPECT_EQ(clocks_event_reason_names(0x4 | 0x200 | (std::uint64_t{1} << 63)),
            (std::vector<std::string>{"sw_power_cap", "0x200", "0x8000000000000000"}));
}

TEST(PhaseTimes, AddsUpItsPhases) {
  PhaseTimes t;
  t[Phase::kPrefill] += 1.5;
  t[Phase::kDecode] += 2.0;
  t[Phase::kProbe] += 0.25;
  t[Phase::kAnswer] += 4.0;
  t[Phase::kDecode] += 1.0;
  EXPECT_EQ(t.prefill_ms, 1.5);
  EXPECT_EQ(t.decode_ms, 3.0);
  EXPECT_EQ(t.probe_ms, 0.25);
  EXPECT_EQ(t.answer_ms, 4.0);
  EXPECT_EQ(t.total_ms(), 8.75);
}

TEST(SummarizeGpuSamples, TakesTheRangeOfEachReadingAndTheUnionOfReasons) {
  const std::vector<GpuSample> samples = {
      {.temperature_c = 50,
       .sm_clock_mhz = 2370,
       .memory_clock_mhz = 8001,
       .power_limit_mw = 55000,
       .clocks_event_reasons = 0x0,
       .memory_used_bytes = 100},
      {.temperature_c = 58,
       .sm_clock_mhz = 1605,
       .memory_clock_mhz = 8001,
       .power_limit_mw = 50000,
       .clocks_event_reasons = 0x4,
       .memory_used_bytes = 300},
      {.temperature_c = 57,
       .sm_clock_mhz = 2100,
       .memory_clock_mhz = 405,
       .power_limit_mw = 50000,
       .clocks_event_reasons = 0x20,
       .memory_used_bytes = 200},
  };
  const GpuSummary s = summarize(samples);
  EXPECT_EQ(s.samples, 3);
  EXPECT_EQ(s.temperature_start_c, 50u);
  EXPECT_EQ(s.temperature_max_c, 58u);
  EXPECT_EQ(s.temperature_end_c, 57u);
  EXPECT_EQ(s.sm_clock_min_mhz, 1605u);
  EXPECT_EQ(s.sm_clock_mean_mhz, 2025.0);
  EXPECT_EQ(s.sm_clock_max_mhz, 2370u);
  EXPECT_EQ(s.memory_clock_min_mhz, 405u);
  EXPECT_EQ(s.memory_clock_max_mhz, 8001u);
  EXPECT_EQ(s.power_limit_mw, 55000u);  // At the start.
  EXPECT_EQ(s.clocks_event_reasons, 0x24u);
  EXPECT_EQ(s.peak_memory_used_bytes, 300u);
}

TEST(SummarizeGpuSamples, RefusesNoSamples) { EXPECT_THROW(summarize({}), std::invalid_argument); }

TEST(ImpossibleMeanPower, FlagsAReadingAboveOneAndAHalfTimesThePowerLimit) {
  Reading r;
  r.wall_ms = 1000;
  r.energy_mj = 82'000;
  r.gpu.power_limit_mw = 55'000;
  EXPECT_EQ(impossible_mean_power_mw(r), std::nullopt);  // 82 W: below 1.5 x 55 W = 82.5 W.
  r.energy_mj = 83'000;
  EXPECT_EQ(impossible_mean_power_mw(r), 83'000.0);
  r.gpu.power_limit_mw = std::nullopt;  // No limit to compare with.
  EXPECT_EQ(impossible_mean_power_mw(r), std::nullopt);
  r.gpu.power_limit_mw = 55'000;
  r.wall_ms = 0;  // No window to take a rate over.
  EXPECT_EQ(impossible_mean_power_mw(r), std::nullopt);
}

// The fixture is the contract with the Python reader (tests/analysis/test_measurements.py). Its
// values are made up.
TEST(MeasurementJson, WritesTheRecordsOfTheSharedFixture) {
  const Measurement sampled{
      .query_id = 4,
      .seed = 7,
      .prompt_tokens = 120,
      .output_tokens = 1024,
      .idle_power_mw = 13050.5,
      .reading = {.time = {.prefill_ms = 85.25, .decode_ms = 19876.5},
                  .wall_ms = 19990.75,
                  .energy_mj = 512345,
                  .gpu = {.samples = 201,
                          .temperature_start_c = 52,
                          .temperature_max_c = 67,
                          .temperature_end_c = 66,
                          .sm_clock_min_mhz = 1605,
                          .sm_clock_mean_mhz = 2100.25,
                          .sm_clock_max_mhz = 2370,
                          .memory_clock_min_mhz = 8001,
                          .memory_clock_max_mhz = 8001,
                          .power_limit_mw = 55000,
                          .clocks_event_reasons = 0x4 | 0x20,
                          .peak_memory_used_bytes = 4831838208}},
  };
  const Measurement greedy{
      .query_id = 5,
      .seed = std::nullopt,
      .prompt_tokens = 3,
      .output_tokens = 1,
      .idle_power_mw = 12000.0,
      .reading = {.time = {.prefill_ms = 1.5},
                  .wall_ms = 2.0,
                  .energy_mj = 0,
                  .gpu = {.samples = 2,
                          .temperature_start_c = 40,
                          .temperature_max_c = 41,
                          .temperature_end_c = 41,
                          .sm_clock_min_mhz = 210,
                          .sm_clock_mean_mhz = 1290.0,
                          .sm_clock_max_mhz = 2370,
                          .memory_clock_min_mhz = 405,
                          .memory_clock_max_mhz = 8001,
                          .power_limit_mw = std::nullopt,  // Not every GPU reports one.
                          .clocks_event_reasons = 0,
                          .peak_memory_used_bytes = 1048576}},
  };
  const auto lines = fixture_lines();
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_EQ(measurement_json(sampled), lines[0]);
  EXPECT_EQ(measurement_json(greedy), lines[1]);
}

}  // namespace
