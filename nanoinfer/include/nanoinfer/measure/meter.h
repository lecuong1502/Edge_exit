#pragma once

// Measures online queries one at a time (docs/SPEC.md §6.7, RESEARCH_PLAN.md §6.5): GPU time
// per phase, energy, and the GPU's state, against an idle baseline taken first.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "nanoinfer/measure/measurement.h"
#include "nanoinfer/measure/nvml.h"
#include "nanoinfer/measure/phase_timer.h"

namespace nanoinfer::measure {

class QueryMeter {
 public:
  // Measures the idle baseline: waits for the work already queued, lets the GPU settle for
  // `idle_window`, then takes the energy counter's rate over another `idle_window`. Then samples
  // the GPU's state every `sample_interval` during each query, from a thread of its own. Throws
  // std::invalid_argument if either duration is not positive, and std::runtime_error if NVML is not
  // available.
  explicit QueryMeter(std::chrono::milliseconds idle_window,
                      std::chrono::milliseconds sample_interval = std::chrono::milliseconds(100));
  ~QueryMeter();
  QueryMeter(const QueryMeter&) = delete;
  QueryMeter& operator=(const QueryMeter&) = delete;

  const Nvml& nvml() const { return nvml_; }
  double idle_power_mw() const { return idle_power_mw_; }

  // Begins a query: waits for the GPU's queued work, then takes the first sample, reads the energy
  // counter, and starts timer(), which the query may start again (decode_batch() does, after its
  // setup). The query's work and its marks come after.
  void begin();
  // Marks the phases of the query in progress.
  PhaseTimer& timer() { return timer_; }
  // Ends the query: waits for its work, then reads the energy counter and takes the last sample.
  // Throws std::logic_error without a begin(), and what a sample failed with, if one did.
  Reading end();

 private:
  void sample_loop();

  Nvml nvml_;
  PhaseTimer timer_;
  std::chrono::milliseconds interval_;
  double idle_power_mw_ = 0;

  std::chrono::steady_clock::time_point start_;
  std::uint64_t start_energy_mj_ = 0;

  std::mutex mutex_;  // Guards what follows, which the sampling thread shares.
  std::condition_variable wake_;
  bool in_query_ = false;
  std::uint64_t query_ = 0;  // Counts begin()s, so that a sample is kept only by its own query.
  bool stopping_ = false;
  std::vector<GpuSample> samples_;
  std::exception_ptr error_;  // The first failed sample of the query, if any.
  std::thread sampler_;       // Last, so that it starts after everything it reads.
};

}  // namespace nanoinfer::measure
