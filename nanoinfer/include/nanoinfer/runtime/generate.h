#pragma once

// `nanoinfer generate`: runs the queries of a run spec (docs/SPEC.md §5).
//
// This is the minimal version: batch 1, BF16, Qwen2, main sequences only. Traces with a manifest
// (SPEC §6.3) come with #14.

#include <cstdint>
#include <filesystem>
#include <optional>
#include <ostream>

namespace nanoinfer::runtime {

struct GenerateOptions {
  std::filesystem::path spec_dir;
  std::filesystem::path model_dir;  // config.json and safetensors files.
  std::filesystem::path out_dir;    // Created if missing.
  bool greedy = false;              // Decode greedily whatever temperature the run spec sets.
  std::optional<std::uint64_t> seed =
      std::nullopt;  // Needed to sample; recorded as null if absent.
  std::optional<std::int64_t> max_new_tokens = std::nullopt;  // Default: the run spec's.
  std::optional<std::int64_t> max_queries = std::nullopt;     // Default: all. Takes the first ones.
};

// Writes <out_dir>/outputs.jsonl, one line per query:
//   {"query_id": 0, "seed": 7 | null, "output_ids": [...], "sampled_logprobs": [...],
//    "finish_reason": "eos" | "max_tokens"}
// The main sequence is sampled with the run spec's main settings and the key (seed, query_id,
// branch 0, position), or decoded greedily. sampled_logprobs are under the model's own
// distribution (docs/SPEC.md §6.3).
// Until the last query is done the file is named outputs.jsonl.partial, so an interrupted run never
// looks complete; the next run overwrites it. Progress goes to `log`. Throws without writing
// anything if the run spec is invalid, samples without a seed (unless `greedy`), or is for another
// model; if outputs.jsonl exists; or if the model does not fit the device.
void generate(const GenerateOptions& options, std::ostream& log);

}  // namespace nanoinfer::runtime
