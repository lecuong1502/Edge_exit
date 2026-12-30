#pragma once

// Replay (docs/SPEC.md §6.5): applies stopping rules to stored signals to find where each trace
// would exit, without running the model. CUDA-free (ADR-0004).

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <optional>

#include "exitrules/rules.h"
#include "nanoinfer/replay/signal_dir.h"

namespace nanoinfer::replay {

struct Decision {
  std::optional<std::int64_t> exit_pos;    // Output tokens kept; none if the rule never exits.
  std::int64_t checkpoints_evaluated = 0;  // Checkpoints whose signal the rule read.
};

// Where `rule` exits a trace. `signals` is null for a rule that reads no signal.
Decision decide(exitrules::StoppingRule& rule, const TraceEntry& trace,
                const TraceSignals* signals);

// Replays every config of the rules file over every trace, and writes decisions.jsonl,
// configs.jsonl, and, last, manifest.json (kind "decisions") to `out`. Throws std::runtime_error if
// `out` holds a manifest already, or as read_sweep() and read_signal_dir() do, before it writes.
void replay(const std::filesystem::path& signals, const std::filesystem::path& rules,
            const std::filesystem::path& out, std::ostream& log);

}  // namespace nanoinfer::replay
