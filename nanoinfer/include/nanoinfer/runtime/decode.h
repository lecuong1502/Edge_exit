#pragma once

// Decoding of main sequences, alone or as a static batch: greedy, or sampled with the Philox
// sampler (docs/SPEC.md §4.3). A static batch runs a fixed set of up to kMaxRows sequences until
// the last one finishes; each step runs one token of every sequence still going, each at its own
// position. A sequence gets the same bits whatever else is in its batch (ADR-0003, T3).

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "nanoinfer/kernels/sample.h"
#include "nanoinfer/measure/phase_timer.h"
#include "nanoinfer/model/causal_lm.h"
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
  // When asked for: one per output token, kernels::logit_hash() of the logits it was chosen from.
  std::vector<std::uint64_t> logit_hashes;
  FinishReason finish_reason = FinishReason::kMaxTokens;
};

// One sequence of a static batch.
struct Slot {
  KvCache::Sequence sequence;  // A main sequence; its old contents are replaced.
  std::span<const std::int32_t> prompt_ids;
  DecodeOptions options;
};

// Runs each slot's prompt on its sequence from position 0, then decodes all of them together, one
// token per slot per step, each slot until one of `eos_ids` or `max_new_tokens` tokens. Returns
// one Generation per slot, in order. Throws std::invalid_argument if there are no slots or more
// than kMaxRows, two slots share a sequence, a slot's sequence cannot be written from position 0
// (a side branch, or a main sequence with a live branch), a prompt is empty, max_new_tokens < 1,
// or a prompt and max_new_tokens together exceed its sequence's capacity or the model's length;
// all before running any slot; and
// std::runtime_error if logits contain a NaN or +inf, or no finite value.
// With a `timer`, starts it before the first prefill, after allocating its buffers; ends its
// prefill phase once every slot has its first token, and its decode phase when the last slot is
// done.
std::vector<Generation> decode_batch(model::CausalLm& model, KvCache& cache,
                                     std::span<const Slot> slots,
                                     std::span<const std::int32_t> eos_ids,
                                     std::int64_t max_new_tokens, bool logit_hashes = false,
                                     measure::PhaseTimer* timer = nullptr);

// decode_batch() with the one slot {s, prompt_ids, options}, and no logit hashes.
Generation decode(model::CausalLm& model, KvCache& cache, KvCache::Sequence s,
                  std::span<const std::int32_t> prompt_ids, std::span<const std::int32_t> eos_ids,
                  std::int64_t max_new_tokens, const DecodeOptions& options = {});

}  // namespace nanoinfer::runtime
