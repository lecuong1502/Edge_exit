#include "nanoinfer/signals/checkpoints.h"

#include <algorithm>
#include <charconv>
#include <stdexcept>

namespace nanoinfer::signals {

namespace {

[[noreturn]] void refuse(const std::string& what) {
  throw std::invalid_argument("checkpoints: " + what);
}

std::vector<Checkpoint> at_cues(const CheckpointRule& rule, const io::RunSpec& spec,
                                std::span<const std::int32_t> output_ids,
                                std::int64_t last_exit_pos) {
  const auto cues = spec.cue_sets.find(rule.cue_set);
  if (cues == spec.cue_sets.end()) refuse("the run spec has no cue set '" + rule.cue_set + "'");
  std::vector<Checkpoint> out;
  const auto size = static_cast<std::int64_t>(output_ids.size());
  for (std::int64_t p = 0; p <= std::min(last_exit_pos, size); ++p) {
    std::int64_t longest = 0;  // Of the cues that end at p, or start there.
    for (const std::vector<std::int32_t>& cue : cues->second) {
      const auto n = static_cast<std::int64_t>(cue.size());
      const std::int64_t first = rule.after_cue ? p - n : p;
      if (first >= 0 && first + n <= size &&
          std::ranges::equal(output_ids.subspan(first, n), cue)) {
        longest = std::max(longest, n);
      }
    }
    if (longest > 0) {
      out.push_back({.position = p, .exit_position = rule.after_cue ? p - longest : p});
    }
  }
  return out;
}

std::vector<Checkpoint> every_checkpoint(const CheckpointRule& rule, const io::RunSpec& spec,
                                         std::span<const std::int32_t> output_ids,
                                         std::int64_t last_exit_pos) {
  if (rule.kind == CheckpointKind::kCue) return at_cues(rule, spec, output_ids, last_exit_pos);
  if (rule.kind == CheckpointKind::kEveryN && rule.n < 1) refuse("every_n needs a positive n");
  std::vector<Checkpoint> out;
  const auto size = static_cast<std::int64_t>(output_ids.size());
  for (std::int64_t p = 1; p <= std::min(last_exit_pos, size); ++p) {
    const bool here = rule.kind == CheckpointKind::kEveryToken ||
                      (rule.kind == CheckpointKind::kEveryN && p % rule.n == 0) ||
                      (rule.kind == CheckpointKind::kStep &&
                       std::ranges::find(spec.step_boundary_ids, output_ids[p - 1]) !=
                           spec.step_boundary_ids.end());
    if (here) out.push_back({.position = p, .exit_position = p});
  }
  return out;
}

}  // namespace

std::string_view kind_name(CheckpointKind kind) {
  switch (kind) {
    case CheckpointKind::kCue:
      return "cue";
    case CheckpointKind::kStep:
      return "step";
    case CheckpointKind::kEveryN:
      return "every_n";
    case CheckpointKind::kEveryToken:
      return "every_token";
  }
  throw std::logic_error("unknown checkpoint kind");
}

CheckpointRule parse_checkpoint_rule(std::string_view text) {
  const std::size_t colon = text.find(':');
  const std::string_view name = text.substr(0, colon);
  const std::string_view argument =
      colon == std::string_view::npos ? std::string_view() : text.substr(colon + 1);
  if (text == "step") return {.kind = CheckpointKind::kStep};
  if (text == "every_token") return {.kind = CheckpointKind::kEveryToken};
  if ((name == "cue" || name == "after_cue") && !argument.empty()) {
    return {.kind = CheckpointKind::kCue,
            .cue_set = std::string(argument),
            .after_cue = name == "after_cue"};
  }
  if (name == "every_n") {
    CheckpointRule rule{.kind = CheckpointKind::kEveryN};
    const auto [end, err] =
        std::from_chars(argument.data(), argument.data() + argument.size(), rule.n);
    if (err == std::errc() && end == argument.data() + argument.size() && rule.n > 0) return rule;
  }
  refuse("'" + std::string(text) +
         "' is not step, every_token, every_n:<n>, cue:<set>, or after_cue:<set>");
}

std::vector<Checkpoint> place_checkpoints(const CheckpointRule& rule, const io::RunSpec& spec,
                                          std::span<const std::int32_t> output_ids,
                                          std::int64_t last_exit_pos) {
  if (rule.limit && *rule.limit < 1) refuse("the limit must be positive");
  auto out = every_checkpoint(rule, spec, output_ids, last_exit_pos);
  if (rule.limit && std::ssize(out) > *rule.limit)
    out.resize(static_cast<std::size_t>(*rule.limit));
  return out;
}

}  // namespace nanoinfer::signals
