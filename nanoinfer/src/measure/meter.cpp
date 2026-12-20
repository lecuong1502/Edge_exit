#include "nanoinfer/measure/meter.h"

#include <cuda_runtime.h>

#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>

#include "nanoinfer/device_array.h"

namespace nanoinfer::measure {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::chrono::milliseconds positive(std::chrono::milliseconds d, const char* what) {
  if (d.count() <= 0) throw std::invalid_argument(std::string("QueryMeter: ") + what);
  return d;
}

}  // namespace

QueryMeter::QueryMeter(std::chrono::milliseconds idle_window,
                       std::chrono::milliseconds sample_interval)
    : interval_(positive(sample_interval, "the sample interval must be positive")) {
  positive(idle_window, "the idle window must be positive");
  check_cuda(cudaDeviceSynchronize(), "waiting for the GPU to be idle");
  // A GPU that has just worked draws more for a while as its clocks come down: let it settle
  // for as long again, so that the baseline is the GPU at rest.
  std::this_thread::sleep_for(idle_window);
  const std::uint64_t e0 = nvml_.energy_mj();
  const auto t0 = Clock::now();
  std::this_thread::sleep_for(idle_window);
  const std::uint64_t e1 = nvml_.energy_mj();
  idle_power_mw_ = static_cast<double>(e1 - e0) / (ms_since(t0) / 1000.0);
  sampler_ = std::thread([this] { sample_loop(); });
}

QueryMeter::~QueryMeter() {
  {
    const std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_all();
  sampler_.join();
}

void QueryMeter::sample_loop() {
  std::unique_lock lock(mutex_);
  while (!stopping_) {
    wake_.wait_for(lock, interval_);
    if (in_query_ && !stopping_) {
      const std::uint64_t query = query_;
      lock.unlock();  // NVML calls take a while; begin() and end() need not wait for them.
      std::optional<GpuSample> s;
      std::exception_ptr error;
      try {
        s = nvml_.sample();
      } catch (...) {
        error = std::current_exception();  // end() rethrows it, rather than terminate here.
      }
      lock.lock();
      if (in_query_ && query_ == query) {
        if (s) samples_.push_back(*s);
        if (error && !error_) error_ = error;
      }
    }
  }
}

void QueryMeter::begin() {
  check_cuda(cudaDeviceSynchronize(), "waiting for the GPU before a query");
  const GpuSample first = nvml_.sample();
  {
    const std::lock_guard lock(mutex_);
    samples_.assign(1, first);
    error_ = nullptr;
    in_query_ = true;
    ++query_;
  }
  start_energy_mj_ = nvml_.energy_mj();
  start_ = Clock::now();
  timer_.start();
}

Reading QueryMeter::end() {
  {
    const std::lock_guard lock(mutex_);
    if (!in_query_) throw std::logic_error("QueryMeter: end() without begin()");
  }
  Reading r;
  r.time = timer_.finish();
  check_cuda(cudaDeviceSynchronize(), "waiting for the GPU after a query");
  r.energy_mj = nvml_.energy_mj() - start_energy_mj_;
  r.wall_ms = ms_since(start_);
  const GpuSample last = nvml_.sample();
  std::vector<GpuSample> samples;
  std::exception_ptr error;
  {
    const std::lock_guard lock(mutex_);
    in_query_ = false;
    samples = std::move(samples_);
    error = error_;
  }
  if (error) std::rethrow_exception(error);
  samples.push_back(last);
  r.gpu = summarize(samples);
  return r;
}

}  // namespace nanoinfer::measure
