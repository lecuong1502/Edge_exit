#pragma once

// `nanoinfer signals`: the signal pass over stored traces (docs/SPEC.md §5, §6.4).

#include <cstdint>
#include <filesystem>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "nanoinfer/signals/extractor.h"

namespace nanoinfer::runtime {

struct SignalsOptions {
  std::filesystem::path traces_dir;  // Of `nanoinfer generate`.
  std::filesystem::path model_dir;   // The model the traces were made with.
  // A run spec to use in place of the traces' own, for what signals and side branches read, such as
  // new inserted strings (docs/SPEC.md §5). It must fit the traces (io::require_same_traces()).
  std::filesystem::path spec_dir = {};
  std::filesystem::path out_dir;  // Created if missing.
  std::vector<std::string> extractors;
  // The hidden states to store, for probe training: these layers (CausalLm::keep_hidden()) of the
  // last token before each checkpoint of `hidden_at` (signals::parse_checkpoint_rule()). Only for
  // traces of a dev or train split (ADR-0005).
  std::vector<int> hidden_layers;
  std::string hidden_at;
  std::optional<std::int64_t> max_queries = std::nullopt;  // Default: all. Takes the first ones.
  int batch = 16;           // Side branches decoded at once, 1 to 16. Changes no output bit.
  bool cuda_graphs = true;  // Launch CUDA graphs (docs/SPEC.md §4.3). Changes no output bit.
};

// Runs each trace through the model again, computes the signals of `options.extractors`, which
// `registry` names, at their checkpoints, and writes the signals directory of docs/SPEC.md §6.4,
// manifest last. The files are a function of the traces, the model, and the options: running again
// gives the same bytes. An interrupted run resumes as `nanoinfer generate` does, unless it stores
// hidden states.
//
// Throws, before the weights are uploaded, if the options, the traces, or the model do not
// fit each other or the device.
void signals(const SignalsOptions& options, std::ostream& log,
             const signals::ExtractorRegistry& registry = signals::builtin_extractors());

}  // namespace nanoinfer::runtime
