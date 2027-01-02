#pragma once

// Where checkpoints go in a trace (docs/SPEC.md §6.4, §7). CUDA-free.
//
// Positions count output tokens: position p stands after the first p. A checkpoint reads the prefix
// up to its position, and an exit there keeps the tokens up to its exit position.

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/io/run_spec.h"

namespace nanoinfer::signals {

enum class CheckpointKind { kCue, kStep, kEveryN, kEveryToken };

// "cue", "step", "every_n", or "every_token", as signal files spell it.
std::string_view kind_name(CheckpointKind kind);

struct CheckpointRule {
  CheckpointKind kind = CheckpointKind::kStep;
  std::string cue_set{};   // kCue: one of the run spec's cue_sets.
  bool after_cue = false;  // kCue: after the cue's last token, exiting before its first.
  std::int64_t n = 0;      // kEveryN.
  // Only the first ones of a trace, for a method that gives up after so many; none for all.
  std::optional<std::int64_t> limit = std::nullopt;
};

// "step", "every_token", "every_n:<n>", "cue:<set>" (before the cue), or "after_cue:<set>". Throws
// std::invalid_argument on anything else.
CheckpointRule parse_checkpoint_rule(std::string_view text);

struct Checkpoint {
  std::int64_t position = 0;
  std::int64_t exit_position = 0;
  bool operator==(const Checkpoint&) const = default;
};

// The checkpoints of a trace, at increasing positions, none after `last_exit_pos`:
// - kStep: after each token that has a "\n\n" in its text;
// - kCue: before each occurrence of a cue of the set, or after it. Where cues overlap, a position
//   has one checkpoint, and it exits before the longest cue that ends there;
// - kEveryN: after every n tokens;
// - kEveryToken: after each token.
// Throws std::invalid_argument if the run spec has no such cue set, or n or the limit is not
// positive.
std::vector<Checkpoint> place_checkpoints(const CheckpointRule& rule, const io::RunSpec& spec,
                                          std::span<const std::int32_t> output_ids,
                                          std::int64_t last_exit_pos);

}  // namespace nanoinfer::signals
