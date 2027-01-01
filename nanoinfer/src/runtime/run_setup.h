#pragma once

// What `nanoinfer generate`, `signals`, and `answers` do before they run: check the model and the
// device against the run spec or the traces, and describe the run for its manifest.

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "nanoinfer/io/manifest.h"
#include "nanoinfer/io/run_spec.h"
#include "nanoinfer/io/trace.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/runtime/kv_cache.h"

namespace nanoinfer::runtime {

// Each check throws std::runtime_error saying what does not fit.

// Checks that `model_dir` holds the run spec's model. The main models share shapes (ADR-0007), so
// the wrong weights would load and run. A quantized model's manifest names the model it was made
// from. A snapshot directory of the Hugging Face cache is named by its revision; another directory
// cannot be checked, which `log` says.
void check_model(const io::RunSpec& spec, const std::filesystem::path& model_dir,
                 const std::optional<io::QuantizedModel>& quantized, std::ostream& log);

// Checks that the weights are of the precision asked for, and reads a quantized model's manifest;
// nullopt for BF16.
std::optional<io::QuantizedModel> check_precision(const std::string& precision,
                                                  const std::filesystem::path& model_dir);

// Checks that a run fits the model's positions and the device's free memory, before the slow
// weight upload (docs/SPEC.md §4.5), and logs the sizes.
void require_memory(const std::filesystem::path& model_dir, const model::ModelConfig& config,
                    const KvCacheSize& kv_size, int max_length, std::ostream& log);

// The SHA-256 of each weight file of the model, which the manifest records (docs/SPEC.md §6.1).
std::map<std::string, std::string> checkpoint_sha256(const std::filesystem::path& model_dir,
                                                     std::ostream& log);

// The device the run uses (docs/SPEC.md §6.1): CUDA device 0.
io::DeviceRecord device_record();

// Stored traces, and the run spec to use with them: their own, or the one given in its place. The
// inputs of `set.manifest` name the one used.
struct StoredTraces {
  std::filesystem::path dir;
  io::TraceSet set;
  io::RunSpec spec = {};
  std::optional<io::QuantizedModel> quantized = {};
  std::map<std::uint32_t, std::vector<std::int32_t>> prompts = {};  // By query_id.
};

// Reads the traces, the first `max_queries` of them if given, and the run spec that their manifest
// names, or `spec_dir` in its place if that is not empty and fits the traces, and checks that
// `model_dir` holds their model at their precision. Does not hash the weights: derived_manifest()
// does.
StoredTraces open_traces(const std::filesystem::path& traces_dir,
                         const std::filesystem::path& spec_dir,
                         const std::filesystem::path& model_dir,
                         std::optional<std::int64_t> max_queries, std::ostream& log);

// The manifest fields of what this run computes over `traces`: theirs, but for this engine's commit
// and device, and the run spec it used, and with the traces as the first input. Hashes the weights,
// and checks that they are the ones the traces were made with.
io::TracesManifest derived_manifest(const StoredTraces& traces,
                                    const std::filesystem::path& model_dir, std::ostream& log);

// Captures every graph a run of up to `rows` rows needs, so that a lack of memory shows at once,
// and logs how many, their memory, and the time.
void capture_graphs(model::CausalLm& model, KvCache& cache, int rows, std::ostream& log);

}  // namespace nanoinfer::runtime
