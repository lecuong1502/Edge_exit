#pragma once

// `nanoinfer generate`: runs the queries of a run spec (docs/SPEC.md §5).
//
// This is the minimal version: greedy, batch 1, BF16, Qwen2. It writes output IDs only. Traces
// with a manifest (SPEC §6.3) come with #14, and sampling with #10.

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
  std::optional<std::int64_t> max_new_tokens = std::nullopt;  // Default: the run spec's.
  std::optional<std::int64_t> max_queries = std::nullopt;     // Default: all. Takes the first ones.
};

// Writes <out_dir>/outputs.jsonl, one line per query:
//   {"query_id": 0, "output_ids": [...], "finish_reason": "eos" | "max_tokens"}
// Until the last query is done the file is named outputs.jsonl.partial, so an interrupted run never
// looks complete; the next run overwrites it. Progress goes to `log`. Throws without writing
// anything if the run spec is invalid, asks for sampling (unless `greedy`), or is for another
// model; if outputs.jsonl exists; or if the model does not fit the device.
void generate(const GenerateOptions& options, std::ostream& log);

}  // namespace nanoinfer::runtime
