#pragma once

// Decoding of one sequence at batch 1: greedy, or sampled with the Philox sampler
// (docs/SPEC.md §4.3).

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "nanoinfer/kernels/sample.h"
#include "nanoinfer/model/qwen2.h"
#include "nanoinfer/runtime/kv_cache.h"

namespace nanoinfer::runtime {

enum class FinishReason { kEos, kMaxTokens };

// "eos" or "max_tokens", as traces spell it (docs/SPEC.md §6.3).
std::string_view finish_reason_name(FinishReason reason);

// How to choose each token, and the sampler key of the sequence. The key's position is the
// position of each drawn token.
struct DecodeOptions {
  kernels::SamplingParams sampling;  // Temperature 0 (the default) is greedy.
  std::uint64_t seed = 0;
  std::uint32_t query_id = 0;
  std::uint64_t branch_id = 0;  // 0 for the main sequence.
};

struct Generation {
  std::vector<std::int32_t> output_ids;  // Ends with the EOS token if there was one.
  // One per output token: its log probability under the model's own distribution (temperature 1,
  // no top-k or top-p), whatever the sampling settings (docs/SPEC.md §6.3).
  std::vector<float> sampled_logprobs;
  FinishReason finish_reason = FinishReason::kMaxTokens;
};

// Runs the prompt on main sequence `s` from position 0, replacing whatever it held, then appends
// one token at a time until one of `eos_ids` or `max_new_tokens` tokens. Throws
// std::invalid_argument if the prompt is empty, max_new_tokens < 1, or the two together exceed the
// sequence's capacity or the model's length, and std::runtime_error if the logits contain a NaN or
// +inf, or no finite value.
Generation decode(model::Qwen2& model, KvCache& cache, KvCache::Sequence s,
                  std::span<const std::int32_t> prompt_ids, std::span<const std::int32_t> eos_ids,
                  std::int64_t max_new_tokens, const DecodeOptions& options = {});

}  // namespace nanoinfer::runtime
