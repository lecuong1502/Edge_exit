#pragma once

// GPU time per phase of a query, from CUDA events (docs/SPEC.md §6.7, RESEARCH_PLAN.md §6.5).

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

#include "nanoinfer/measure/measurement.h"

namespace nanoinfer::measure {

// Marks the boundaries between the phases of one query at a time with CUDA events in the legacy
// default stream. Such an event is recorded only once all work queued before it, in that stream
// and in every blocking stream (the model's), is done; so each phase is the GPU time from the
// previous mark to the end of the work queued in it. Marking never waits: only finish() does.
class PhaseTimer {
 public:
  PhaseTimer() = default;
  ~PhaseTimer();
  PhaseTimer(const PhaseTimer&) = delete;
  PhaseTimer& operator=(const PhaseTimer&) = delete;

  // Begins a query: every phase starts at zero.
  void start();
  // Adds the time since start() or the previous end() to `phase`. Throws std::logic_error outside
  // a query.
  void end(Phase phase);
  // Waits for the last mark and returns the query's phases, which ends the query. Throws
  // std::logic_error outside a query.
  PhaseTimes finish();

 private:
  cudaEvent_t record();  // The next event of the pool, recorded now.

  std::vector<cudaEvent_t> events_;  // A pool, reused by every query.
  std::vector<Phase> phases_;        // phases_[i] ends at events_[i + 1].
  std::size_t used_ = 0;             // Events recorded in this query; 0 outside one.
};

}  // namespace nanoinfer::measure
