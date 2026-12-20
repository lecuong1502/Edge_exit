#pragma once

// One measurement record per online query (docs/SPEC.md §6.7), and the CUDA-free parts of making
// it: phase times, a summary of GPU readings, and the JSON line. The readings themselves come from
// CUDA events and NVML (nanoinfer/measure/meter.h).

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace nanoinfer::measure {

// The phases of a query whose GPU time is reported apart (RESEARCH_PLAN.md §6.1, §6.5).
enum class Phase { kPrefill, kDecode, kProbe, kAnswer };

// GPU time per phase, in milliseconds.
struct PhaseTimes {
  double prefill_ms = 0;
  double decode_ms = 0;
  double probe_ms = 0;
  double answer_ms = 0;

  double& operator[](Phase phase);
  double total_ms() const { return prefill_ms + decode_ms + probe_ms + answer_ms; }
};

// One reading of the GPU's state through NVML.
struct GpuSample {
  unsigned temperature_c = 0;
  unsigned sm_clock_mhz = 0;
  unsigned memory_clock_mhz = 0;
  std::optional<unsigned> power_limit_mw;  // The enforced limit; not every GPU reports one.
  std::uint64_t clocks_event_reasons = 0;  // NVML's nvmlClocksEventReason* bits.
  std::uint64_t memory_used_bytes = 0;     // The whole device's, other processes included.
};

// The GPU's state over one query, from the samples taken during it.
struct GpuSummary {
  int samples = 0;
  unsigned temperature_start_c = 0;
  unsigned temperature_max_c = 0;
  unsigned temperature_end_c = 0;
  unsigned sm_clock_min_mhz = 0;
  double sm_clock_mean_mhz = 0;
  unsigned sm_clock_max_mhz = 0;
  unsigned memory_clock_min_mhz = 0;
  unsigned memory_clock_max_mhz = 0;
  std::optional<unsigned> power_limit_mw;  // At the start.
  std::uint64_t clocks_event_reasons = 0;  // Every reason seen in any sample.
  std::uint64_t peak_memory_used_bytes = 0;
};

// Summarizes samples in the order they were taken. Throws std::invalid_argument if there are none.
GpuSummary summarize(std::span<const GpuSample> samples);

// The name of each set bit of an NVML clocks event reason mask, lowest bit first, such as
// "sw_power_cap". A bit this list does not know is written in hexadecimal, such as "0x200".
std::vector<std::string> clocks_event_reason_names(std::uint64_t mask);

// What one query measured (nanoinfer/measure/meter.h).
struct Reading {
  PhaseTimes time;              // From CUDA events.
  double wall_ms = 0;           // Host clock, over the same window as the energy.
  std::uint64_t energy_mj = 0;  // Difference of NVML's total energy counter over the query.
  GpuSummary gpu;
};

// The mean power of a reading if it is above 1.5 times the power limit, which no real query can
// draw: the energy counter must have jumped. None if it is below, or the limit is unknown.
std::optional<double> impossible_mean_power_mw(const Reading& r);

struct Measurement {
  std::uint32_t query_id = 0;
  std::optional<std::uint64_t> seed;  // The run's --seed; none if it had none.
  std::int64_t prompt_tokens = 0;
  std::int64_t output_tokens = 0;
  double idle_power_mw = 0;  // The run's idle baseline, measured before its first query.
  Reading reading;
};

// The record as one line of JSON, without the newline (docs/SPEC.md §6.7).
std::string measurement_json(const Measurement& m);

}  // namespace nanoinfer::measure
