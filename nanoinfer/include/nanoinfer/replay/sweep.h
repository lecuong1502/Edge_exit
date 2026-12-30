#pragma once

// The rules file of edgeexit-replay (docs/SPEC.md §6.5): which stopping rules to replay, and over
// which grid of parameters. JSON. CUDA-free.

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "exitrules/rules.h"

namespace nanoinfer::replay {

// One stopping rule with one value for each parameter.
struct RuleConfig {
  exitrules::RuleParams params;
  std::optional<std::string> extractor;        // name@version; none if the rule reads no signal.
  std::optional<std::int64_t> exit_suffix_id;  // The run spec's variant; none for "never".
};

// Expands each entry of "rules" over its parameters: a parameter given as a list takes each of its
// values, the last parameter changing fastest. Throws std::runtime_error, naming the file and the
// place in it, on an unknown rule or key, a missing one, or a value the rule refuses.
std::vector<RuleConfig> read_sweep(const std::filesystem::path& path);

// One line of configs.jsonl, without the newline.
std::string config_json(std::size_t index, const RuleConfig& c);

}  // namespace nanoinfer::replay
