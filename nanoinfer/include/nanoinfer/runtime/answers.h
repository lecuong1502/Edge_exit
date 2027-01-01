#pragma once

// `nanoinfer answers`: exit answers on side branches of stored traces (docs/SPEC.md §5, §6.6).

#include <cstdint>
#include <filesystem>
#include <optional>
#include <ostream>

namespace nanoinfer::runtime {

struct AnswersOptions {
  std::filesystem::path traces_dir;  // Of `nanoinfer generate`.
  std::filesystem::path model_dir;   // The model the traces were made with.
  // A run spec to use in place of the traces' own, for what signals and side branches read, such as
  // new inserted strings (docs/SPEC.md §5). It must fit the traces (io::require_same_traces()).
  std::filesystem::path spec_dir = {};
  std::filesystem::path out_dir;  // Created if missing; keeps the answers of earlier runs.
  // What to answer, one of the two. A requests file (io::read_answer_requests()):
  std::filesystem::path requests;
  // Or, for correctness labels, the first step checkpoint of each trace and every `step_stride`-th
  // after it, with one exit suffix.
  std::optional<std::int64_t> step_stride = std::nullopt;
  std::uint32_t exit_suffix_id = 0;
  // For step_stride: only the first traces. Default: all.
  std::optional<std::int64_t> max_queries = std::nullopt;
  int batch = 16;           // Side branches decoded at once, 1 to 16. Changes no output bit.
  bool cuda_graphs = true;  // Launch CUDA graphs (docs/SPEC.md §4.3). Changes no output bit.
};

// Generates the exit answers that `options.out_dir` does not have yet, with the run spec's
// exit_answer settings, and writes answers.jsonl and its manifest (docs/SPEC.md §6.6). A run that
// stops is resumed by running again. Throws, before the weights are uploaded, if the
// options, the requests, the traces, or the model do not fit each other or the device.
void answers(const AnswersOptions& options, std::ostream& log);

}  // namespace nanoinfer::runtime
