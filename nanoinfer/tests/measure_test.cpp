// Phase timing with CUDA events and readings through NVML (label "gpu"; docs/SPEC.md §6.7).
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <chrono>
#include <stdexcept>
#include <thread>

#include "nanoinfer/device.h"
#include "nanoinfer/measure/meter.h"
#include "nanoinfer/measure/nvml.h"
#include "nanoinfer/measure/phase_timer.h"

namespace {

using namespace std::chrono_literals;
using nanoinfer::measure::Nvml;
using nanoinfer::measure::Phase;
using nanoinfer::measure::PhaseTimer;
using nanoinfer::measure::PhaseTimes;
using nanoinfer::measure::QueryMeter;

// A host sleep is long next to the microseconds an event takes, so it bounds each phase from
// below; the bound above only catches a phase given the wrong interval.
constexpr double kSlackMs = 150;

TEST(PhaseTimer, GivesEachPhaseTheTimeSinceTheLastMark) {
  PhaseTimer timer;
  timer.start();
  std::this_thread::sleep_for(20ms);
  timer.end(Phase::kPrefill);
  std::this_thread::sleep_for(40ms);
  timer.end(Phase::kDecode);
  std::this_thread::sleep_for(10ms);
  timer.end(Phase::kProbe);
  timer.end(Phase::kDecode);  // Back to back: next to nothing.
  const PhaseTimes t = timer.finish();
  EXPECT_GE(t.prefill_ms, 19.5);
  EXPECT_LT(t.prefill_ms, 20 + kSlackMs);
  EXPECT_GE(t.decode_ms, 39.5);
  EXPECT_LT(t.decode_ms, 40 + kSlackMs);
  EXPECT_GE(t.probe_ms, 9.5);
  EXPECT_LT(t.probe_ms, 10 + kSlackMs);
  EXPECT_EQ(t.answer_ms, 0.0);
}

// The events are in the default stream, so a mark waits for the GPU work before it: a phase is
// GPU time, not the time the host took to queue its work.
TEST(PhaseTimer, APhaseLastsUntilTheWorkQueuedInItIsDone) {
  PhaseTimer timer;
  timer.start();
  ASSERT_EQ(cudaLaunchHostFunc(
                nullptr, [](void*) { std::this_thread::sleep_for(30ms); }, nullptr),
            cudaSuccess);
  timer.end(Phase::kPrefill);  // Queued at once; recorded once the work above is done.
  const PhaseTimes t = timer.finish();
  EXPECT_GE(t.prefill_ms, 29.5);
}

TEST(PhaseTimer, EachStartBeginsAQueryAtZero) {
  PhaseTimer timer;
  for (int query = 0; query < 3; ++query) {
    timer.start();
    std::this_thread::sleep_for(5ms);
    timer.end(query == 1 ? Phase::kAnswer : Phase::kPrefill);
    const PhaseTimes t = timer.finish();
    EXPECT_EQ(query == 1 ? t.prefill_ms : t.answer_ms, 0.0) << query;
    EXPECT_LT(t.total_ms(), 5 + kSlackMs) << query;
  }
}

TEST(PhaseTimer, RefusesAMarkOutsideAQuery) {
  PhaseTimer timer;
  EXPECT_THROW(timer.end(Phase::kDecode), std::logic_error);
  EXPECT_THROW(timer.finish(), std::logic_error);
  timer.start();
  (void)timer.finish();
  EXPECT_THROW(timer.end(Phase::kDecode), std::logic_error);
}

TEST(Nvml, ReadsTheCudaDeviceInUse) {
  const Nvml nvml;
  EXPECT_EQ(nvml.device_name(), nanoinfer::query_device(0).name);
  EXPECT_FALSE(nvml.driver_version().empty());
  const auto s = nvml.sample();
  EXPECT_GT(s.temperature_c, 0u);
  EXPECT_LT(s.temperature_c, 120u);
  EXPECT_GT(s.sm_clock_mhz, 0u);
  EXPECT_GT(s.memory_clock_mhz, 0u);
  EXPECT_GT(s.memory_used_bytes, 0u);
  const std::uint64_t before = nvml.energy_mj();
  std::this_thread::sleep_for(300ms);  // The counter moves about every 100 ms.
  EXPECT_GT(nvml.energy_mj(), before);
}

TEST(QueryMeter, MeasuresAnIdleBaselineThenEachQuery) {
  QueryMeter meter(300ms, 20ms);
  EXPECT_GT(meter.idle_power_mw(), 0.0);
  EXPECT_LT(meter.idle_power_mw(), 1e6);  // A 6 GB laptop GPU, not a kilowatt.
  for (int query = 0; query < 2; ++query) {
    meter.begin();
    std::this_thread::sleep_for(10ms);
    meter.timer().end(Phase::kPrefill);
    std::this_thread::sleep_for(290ms);
    meter.timer().end(Phase::kDecode);
    const nanoinfer::measure::Reading r = meter.end();
    EXPECT_GE(r.time.prefill_ms, 9.5) << query;
    EXPECT_GE(r.time.decode_ms, 289.5) << query;
    EXPECT_GE(r.wall_ms, r.time.total_ms()) << query;
    EXPECT_LT(r.wall_ms, 300 + kSlackMs) << query;
    EXPECT_GT(r.energy_mj, 0u) << query;
    EXPECT_GE(r.gpu.samples, 3) << query;  // At the start, every 20 ms, and at the end.
    EXPECT_GE(r.gpu.temperature_max_c, r.gpu.temperature_start_c) << query;
    EXPECT_GE(r.gpu.peak_memory_used_bytes, 1u) << query;
  }
}

TEST(QueryMeter, RefusesAnEndWithoutABeginAndAnEmptyIdleWindow) {
  EXPECT_THROW(QueryMeter(0ms), std::invalid_argument);
  QueryMeter meter(50ms);
  EXPECT_THROW(meter.end(), std::logic_error);
}

}  // namespace
