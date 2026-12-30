#pragma once

// Trace records (docs/SPEC.md §6.3), written one JSON line each, and read back with their manifest;
// and the logit hashes beside them. CUDA-free.

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/io/manifest.h"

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

// The last position at which a method can still exit (docs/SPEC.md §6.4): the largest p such that
// no spelling of "</think>" is complete within the first p output tokens, and a token follows them.
// Throws std::invalid_argument if `output_ids` is empty.
std::int64_t last_exit_pos(std::span<const std::int32_t> output_ids,
                           std::span<const std::vector<std::int32_t>> spellings);

// The record as one line of traces.jsonl, without the newline.
std::string trace_json(const TraceRecord& r);

// One line of logit_hashes.jsonl, without the newline: the query, the seed, and for each output
// token the logit_hash of the logits it was chosen from, as 16 lowercase hexadecimal digits.
std::string logit_hashes_json(std::uint32_t query_id, std::optional<std::uint64_t> seed,
                              std::span<const std::uint64_t> hashes);

// The output directory of `nanoinfer generate`.
struct TraceSet {
  TracesManifest manifest;
  std::string manifest_sha256;
  std::vector<TraceRecord> traces;  // In file order.
};

// Reads the manifest and traces.jsonl of `dir`. Throws std::runtime_error, naming the file, on
// another schema version or kind, a missing field, a traces.jsonl whose SHA-256 changed, or a
// record that is malformed, empty, of another seed than the manifest's, or of a query that has one
// already.
TraceSet read_traces(const std::filesystem::path& dir);

}  // namespace nanoinfer::io
