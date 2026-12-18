#pragma once

// Greedy decoding of one sequence at batch 1.

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "nanoinfer/model/qwen2.h"
#include "nanoinfer/runtime/kv_cache.h"

namespace nanoinfer::runtime {

enum class FinishReason { kEos, kMaxTokens };

// "eos" or "max_tokens", as traces spell it (docs/SPEC.md §6.3).
std::string_view finish_reason_name(FinishReason reason);

struct Generation {
  std::vector<std::int32_t> output_ids;  // Ends with the EOS token if there was one.
  FinishReason finish_reason = FinishReason::kMaxTokens;
};

// Runs the prompt on main sequence `s` from position 0, replacing whatever it held, then appends
// the most likely token (the lowest ID on a tie) until one of `eos_ids` or `max_new_tokens` tokens.
// Throws std::invalid_argument if the prompt is empty, max_new_tokens < 1, or the two together
// exceed the sequence's capacity or the model's length, and std::runtime_error if the logits
// contain a NaN.
Generation greedy_decode(model::Qwen2& model, KvCache& cache, KvCache::Sequence s,
                         std::span<const std::int32_t> prompt_ids,
                         std::span<const std::int32_t> eos_ids, std::int64_t max_new_tokens);

}  // namespace nanoinfer::runtime
