#pragma once

// Reads a run spec directory written by `python -m edgeexit.runspec build` (docs/SPEC.md §6.2):
// what to run, in token IDs (ADR-0006). CUDA-free.
//
// Only the fields the engine uses today are read; later milestones add the probe strings, cue
// sets, and side-branch settings.

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace nanoinfer::io {

class RunSpecError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Sampling {
  double temperature = 0.0;  // 0 means greedy.
  double top_p = 1.0;        // 1 means off.
  std::int64_t top_k = 0;    // 0 means off.
  std::int64_t max_new_tokens = 0;
};

struct Query {
  std::uint32_t query_id = 0;
  std::vector<std::int32_t> prompt_ids;
};

struct RunSpec {
  std::string model_id;
  std::string model_revision;
  std::string benchmark;        // From the manifest, such as "math500".
  std::string split;            // From the manifest, such as "test".
  std::string manifest_sha256;  // Of manifest.json: how a trace manifest pins its run spec.
  std::int64_t vocab_size = 0;  // The tokenizer's; a model's embedding table can be larger.
  std::vector<std::int32_t> eos_ids;
  // Every tokenization of "</think>" (docs/SPEC.md §6.2), each a non-empty ID sequence.
  std::vector<std::vector<std::int32_t>> think_end_ids;
  Sampling main_sampling;
  std::vector<Query> queries;  // In file order.
};

// Throws RunSpecError, naming the file, if the manifest is missing, has another schema version or
// kind, does not cover both data files, or records a different SHA-256 for one of them (ADR-0005);
// if the files disagree with each other; or if a prompt is empty or has an ID outside the
// vocabulary.
RunSpec read_run_spec(const std::filesystem::path& dir);

}  // namespace nanoinfer::io
