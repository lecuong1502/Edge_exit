#pragma once

// `nanoinfer generate`: runs the queries of a run spec (docs/SPEC.md §5).
//
// Qwen2 or Qwen3 at BF16, FP8, W4, or W3, main sequences only, at batch 1 or as static batches. It
// writes traces with a manifest (SPEC §6.3).

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <ostream>
#include <string>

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
  std::string precision = "bf16";  // docs/SPEC.md §4.2: bf16, fp8, w4-awq, w4-gptq, or w3.
  int batch = 1;  // Queries per static batch, 1 to 16, in run-spec order. Changes no output bit.
  bool logit_hashes = false;  // Also write each output token's logit hash.
  bool cuda_graphs = true;    // Launch CUDA graphs (docs/SPEC.md §4.3). Changes no output bit.
  // Measure each query (docs/SPEC.md §6.7), at batch 1 only and without logit hashes, after
  // letting the GPU settle for `idle_window` and measuring its idle power over another.
  // Changes no output bit.
  bool measure = false;
  std::chrono::milliseconds idle_window{10'000};
};

// Writes <out_dir>/outputs.jsonl, one line per query:
//   {"query_id": 0, "seed": 7 | null, "output_ids": [...], "sampled_logprobs": [...],
//    ["logit_hashes": ["0123456789abcdef", ...],] "finish_reason": "eos" | "max_tokens"}
// Queries run in static batches of `batch`, each batch until its last query finishes, and the
// records keep run-spec order.
// The main sequence is sampled with the run spec's main settings and the key (seed, query_id,
// branch 0, position), or decoded greedily. sampled_logprobs are under the model's own
// distribution (docs/SPEC.md §6.3).
// With `measure`, also writes <out_dir>/measurements.jsonl, one record per query in the same order
// (docs/SPEC.md §6.7).
// Until the last query is done each file is named <name>.partial, so an interrupted run never
// looks complete; the next run overwrites it. Progress goes to `log`. Throws without writing
// anything if the run spec is invalid, samples without a seed (unless `greedy`), or is for another
// model; if outputs.jsonl or measurements.jsonl exists; if `measure` is asked for a batch larger
// than 1, with logit hashes, or with an empty idle window; or if the model does not fit the
// device.
void generate(const GenerateOptions& options, std::ostream& log);

}  // namespace nanoinfer::runtime
