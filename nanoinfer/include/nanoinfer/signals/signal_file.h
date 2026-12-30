#pragma once

// The records of a signals directory (docs/SPEC.md §6.4), one JSON line each. CUDA-free. Replay
// reads them (nanoinfer/replay/signal_dir.h).

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "nanoinfer/signals/checkpoints.h"

namespace nanoinfer::signals {

// A score, or a trial answer as token IDs. An empty trial answer is one that cannot be used.
using SignalValue = std::variant<float, std::vector<std::int32_t>>;

// What an extractor's probes cost over one trace, as an online run would pay it (docs/SPEC.md
// §6.4).
struct ProbeCost {
  std::int64_t tokens = 0;    // Tokens run through the model on side branches.
  std::int64_t forwards = 0;  // Forward passes on side branches, of up to 16 tokens each.
};

// One line of signals/<name>@<version>.jsonl, without the newline. exit_positions are written only
// if one differs from its checkpoint. Throws std::invalid_argument unless there is one value per
// checkpoint and all are of one type, and io::JsonError if a score is not finite.
std::string signal_json(std::uint32_t query_id, std::optional<std::uint64_t> seed,
                        CheckpointKind kind, std::span<const Checkpoint> checkpoints,
                        std::span<const SignalValue> values, const ProbeCost& cost);

// One line of trace_index.jsonl, without the newline.
std::string trace_index_json(std::uint32_t query_id, std::optional<std::uint64_t> seed,
                             std::int64_t last_exit_pos);

// One line of hidden/index.jsonl, without the newline: the trace's checkpoints, whose hidden states
// are rows first_row, first_row + 1, ... of every hidden/<layer>.bf16.bin, each `width` values.
std::string hidden_index_json(std::uint32_t query_id, std::optional<std::uint64_t> seed,
                              CheckpointKind kind, std::span<const Checkpoint> checkpoints,
                              std::int64_t first_row, std::int64_t width);

}  // namespace nanoinfer::signals
