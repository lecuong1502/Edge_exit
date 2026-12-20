#include "nanoinfer/measure/measurement.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string_view>

#include "nanoinfer/io/json.h"

namespace nanoinfer::measure {

double& PhaseTimes::operator[](Phase phase) {
  switch (phase) {
    case Phase::kPrefill:
      return prefill_ms;
    case Phase::kDecode:
      return decode_ms;
    case Phase::kProbe:
      return probe_ms;
    case Phase::kAnswer:
      return answer_ms;
  }
  throw std::invalid_argument("unknown phase");
}

GpuSummary summarize(std::span<const GpuSample> samples) {
  if (samples.empty()) throw std::invalid_argument("summarize: no GPU samples");
  GpuSummary s{.samples = static_cast<int>(samples.size()),
               .temperature_start_c = samples.front().temperature_c,
               .temperature_max_c = samples.front().temperature_c,
               .temperature_end_c = samples.back().temperature_c,
               .sm_clock_min_mhz = samples.front().sm_clock_mhz,
               .sm_clock_max_mhz = samples.front().sm_clock_mhz,
               .memory_clock_min_mhz = samples.front().memory_clock_mhz,
               .memory_clock_max_mhz = samples.front().memory_clock_mhz,
               .power_limit_mw = samples.front().power_limit_mw};
  double sm_clock_sum = 0;
  for (const GpuSample& x : samples) {
    s.temperature_max_c = std::max(s.temperature_max_c, x.temperature_c);
    s.sm_clock_min_mhz = std::min(s.sm_clock_min_mhz, x.sm_clock_mhz);
    s.sm_clock_max_mhz = std::max(s.sm_clock_max_mhz, x.sm_clock_mhz);
    s.memory_clock_min_mhz = std::min(s.memory_clock_min_mhz, x.memory_clock_mhz);
    s.memory_clock_max_mhz = std::max(s.memory_clock_max_mhz, x.memory_clock_mhz);
    s.clocks_event_reasons |= x.clocks_event_reasons;
    s.peak_memory_used_bytes = std::max(s.peak_memory_used_bytes, x.memory_used_bytes);
    sm_clock_sum += x.sm_clock_mhz;
  }
  s.sm_clock_mean_mhz = sm_clock_sum / static_cast<double>(samples.size());
  return s;
}

std::vector<std::string> clocks_event_reason_names(std::uint64_t mask) {
  // Bit i is NVML's nvmlClocksEventReason* (or nvmlClocksThrottleReason*) value 1 << i, in nvml.h
  // of CUDA 12.9; nanoinfer/src/measure/nvml.cpp checks them against the header.
  static constexpr std::array<std::string_view, 9> kNames = {"gpu_idle",
                                                             "applications_clocks_setting",
                                                             "sw_power_cap",
                                                             "hw_slowdown",
                                                             "sync_boost",
                                                             "sw_thermal_slowdown",
                                                             "hw_thermal_slowdown",
                                                             "hw_power_brake_slowdown",
                                                             "display_clock_setting"};
  std::vector<std::string> names;
  for (int bit = 0; bit < 64; ++bit) {
    const std::uint64_t value = std::uint64_t{1} << bit;
    if ((mask & value) == 0) continue;
    if (bit < static_cast<int>(kNames.size())) {
      names.emplace_back(kNames[bit]);
    } else {
      char hex[19];
      std::snprintf(hex, sizeof hex, "0x%llx", static_cast<unsigned long long>(value));
      names.emplace_back(hex);
    }
  }
  return names;
}

std::optional<double> impossible_mean_power_mw(const Reading& r) {
  if (!r.gpu.power_limit_mw || r.wall_ms <= 0) return std::nullopt;
  const double mean_mw = static_cast<double>(r.energy_mj) / (r.wall_ms / 1000);
  if (mean_mw > 1.5 * *r.gpu.power_limit_mw) return mean_mw;
  return std::nullopt;
}

std::string measurement_json(const Measurement& m) {
  const Reading& r = m.reading;
  io::JsonWriter w;
  w.begin_object().key("query_id").value(m.query_id).key("seed");
  if (m.seed) {
    w.value(*m.seed);
  } else {
    w.null();
  }
  w.key("prompt_tokens").value(m.prompt_tokens).key("output_tokens").value(m.output_tokens);
  w.key("time_ms")
      .begin_object()
      .key("prefill")
      .value(r.time.prefill_ms)
      .key("decode")
      .value(r.time.decode_ms)
      .key("probe")
      .value(r.time.probe_ms)
      .key("answer")
      .value(r.time.answer_ms)
      .end_object();
  w.key("wall_ms").value(r.wall_ms).key("energy_mj").value(r.energy_mj);
  w.key("idle_power_mw").value(m.idle_power_mw);

  const GpuSummary& g = r.gpu;
  w.key("gpu").begin_object().key("samples").value(std::int64_t{g.samples});
  w.key("temperature_c")
      .begin_object()
      .key("start")
      .value(g.temperature_start_c)
      .key("max")
      .value(g.temperature_max_c)
      .key("end")
      .value(g.temperature_end_c)
      .end_object();
  w.key("sm_clock_mhz")
      .begin_object()
      .key("min")
      .value(g.sm_clock_min_mhz)
      .key("mean")
      .value(g.sm_clock_mean_mhz)
      .key("max")
      .value(g.sm_clock_max_mhz)
      .end_object();
  w.key("memory_clock_mhz")
      .begin_object()
      .key("min")
      .value(g.memory_clock_min_mhz)
      .key("max")
      .value(g.memory_clock_max_mhz)
      .end_object();
  w.key("power_limit_mw");
  if (g.power_limit_mw) {
    w.value(*g.power_limit_mw);
  } else {
    w.null();
  }
  w.key("clocks_event_reasons").begin_array();
  for (const std::string& name : clocks_event_reason_names(g.clocks_event_reasons)) w.value(name);
  w.end_array();
  w.key("peak_memory_used_bytes").value(g.peak_memory_used_bytes).end_object();
  w.end_object();
  return w.finish();
}

}  // namespace nanoinfer::measure
