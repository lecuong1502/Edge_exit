#include "nanoinfer/measure/phase_timer.h"

#include <stdexcept>

#include "nanoinfer/device_array.h"

namespace nanoinfer::measure {

PhaseTimer::~PhaseTimer() {
  for (cudaEvent_t e : events_) cudaEventDestroy(e);
}

cudaEvent_t PhaseTimer::record() {
  if (used_ == events_.size()) {
    cudaEvent_t e = nullptr;
    check_cuda(cudaEventCreate(&e), "creating a CUDA event");
    events_.push_back(e);
  }
  cudaEvent_t e = events_[used_];
  check_cuda(cudaEventRecord(e, nullptr), "recording a CUDA event");
  ++used_;
  return e;
}

void PhaseTimer::start() {
  used_ = 0;
  phases_.clear();
  record();
}

void PhaseTimer::end(Phase phase) {
  if (used_ == 0) throw std::logic_error("PhaseTimer: a phase ended outside a query");
  record();
  phases_.push_back(phase);
}

PhaseTimes PhaseTimer::finish() {
  if (used_ == 0) throw std::logic_error("PhaseTimer: finish() outside a query");
  check_cuda(cudaEventSynchronize(events_[used_ - 1]), "waiting for the last phase");
  PhaseTimes times;
  for (std::size_t i = 0; i < phases_.size(); ++i) {
    float ms = 0;
    check_cuda(cudaEventElapsedTime(&ms, events_[i], events_[i + 1]), "reading a phase time");
    times[phases_[i]] += ms;
  }
  used_ = 0;
  return times;
}

}  // namespace nanoinfer::measure
