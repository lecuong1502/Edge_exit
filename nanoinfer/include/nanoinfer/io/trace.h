#pragma once

// Trace records (docs/SPEC.md §6.3) and the logit hashes beside them, one JSON line each.
// CUDA-free.

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace nanoinfer::io {

// One trace: a query's main sequence under one seed, with no early exit.
struct TraceRecord {
  std::uint32_t query_id = 0;
  std::optional<std::uint64_t> seed;  // The run's --seed; none if it had none.
  std::vector<std::int32_t> output_ids;
  std::vector<float> sampled_logprobs;
  std::string_view finish_reason;             // "eos" or "max_tokens".
  std::optional<std::int64_t> think_end_pos;  // See think_end_pos().
};

// The index in `output_ids` of the first token of the first match of any spelling of "</think>"
// (the run spec's think_end_ids), or none if no spelling occurs. Matches are searched in the
// output only, never the prompt; where two spellings match, the one starting first wins.
std::optional<std::int64_t> think_end_pos(std::span<const std::int32_t> output_ids,
                                          std::span<const std::vector<std::int32_t>> spellings);

// The record as one line of traces.jsonl, without the newline.
std::string trace_json(const TraceRecord& r);

// One line of logit_hashes.jsonl, without the newline: the query, the seed, and for each output
// token the logit_hash of the logits it was chosen from, as 16 lowercase hexadecimal digits.
std::string logit_hashes_json(std::uint32_t query_id, std::optional<std::uint64_t> seed,
                              std::span<const std::uint64_t> hashes);

}  // namespace nanoinfer::io
