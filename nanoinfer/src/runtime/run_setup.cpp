#include "run_setup.h"

#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "nanoinfer/commit.h"
#include "nanoinfer/device.h"
#include "nanoinfer/device_array.h"
#include "nanoinfer/io/sha256.h"
#include "nanoinfer/measure/nvml.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/model/device_weights.h"

namespace nanoinfer::runtime {

namespace fs = std::filesystem;

namespace {

std::string_view describe(model::WeightFormat format) {
  switch (format) {
    case model::WeightFormat::kBf16:
      return "BF16 weights";
    case model::WeightFormat::kW4:
      return "W4 weights without zero points";
    case model::WeightFormat::kW4ZeroPoints:
      return "W4 weights with zero points";
    case model::WeightFormat::kW3:
      return "W3 weights";
    case model::WeightFormat::kFp8:
      return "FP8 weights";
  }
  throw std::logic_error("unknown weight format");
}

model::WeightFormat weight_format(const std::string& precision) {
  if (precision == "bf16") return model::WeightFormat::kBf16;
  if (precision == "w4-awq") return model::WeightFormat::kW4ZeroPoints;
  if (precision == "w4-gptq") return model::WeightFormat::kW4;
  if (precision == "w3") return model::WeightFormat::kW3;
  if (precision == "fp8") return model::WeightFormat::kFp8;
  throw std::runtime_error("precision '" + precision +
                           "' is not supported: only bf16, fp8, w4-awq, w4-gptq, and w3");
}

// However a directory is spelled, a manifest records one spelling: "a/./b/" is "a/b".
fs::path spelled_once(const fs::path& dir) { return (dir / "").lexically_normal().parent_path(); }

}  // namespace

void check_model(const io::RunSpec& spec, const fs::path& model_dir,
                 const std::optional<io::QuantizedModel>& quantized, std::ostream& log) {
  const fs::path dir = fs::canonical(model_dir);
  if (quantized) {
    if (quantized->model_id != spec.model_id || quantized->model_revision != spec.model_revision) {
      throw std::runtime_error(dir.string() + " is not the run spec's model: it was made from " +
                               quantized->model_id + " at revision " + quantized->model_revision +
                               ", and the run spec needs " + spec.model_id + " at revision " +
                               spec.model_revision);
    }
  } else if (dir.parent_path().filename() == "snapshots") {
    if (dir.filename() != spec.model_revision) {
      throw std::runtime_error(dir.string() + " is not the run spec's model: it needs " +
                               spec.model_id + " at revision " + spec.model_revision);
    }
  } else {
    log << "warning: cannot check that " << dir.string() << " holds " << spec.model_id
        << " at revision " << spec.model_revision << "\n";
  }
  const std::int64_t vocab = model::load_model_config(dir).vocab_size;
  if (spec.vocab_size > vocab) {
    throw std::runtime_error("the run spec's vocabulary (" + std::to_string(spec.vocab_size) +
                             ") is larger than the model's (" + std::to_string(vocab) + ")");
  }
}

std::optional<io::QuantizedModel> check_precision(const std::string& precision,
                                                  const fs::path& model_dir) {
  const model::WeightFormat want = weight_format(precision);
  const model::WeightFormat got = model::load_model_config(model_dir).weight_format;
  if (got != want) {
    throw std::runtime_error(model_dir.string() + " has " + std::string(describe(got)) +
                             ", but precision " + precision + " needs " +
                             std::string(describe(want)));
  }
  if (want == model::WeightFormat::kBf16) return std::nullopt;
  io::QuantizedModel quantized = io::read_quantized_model(model_dir);
  if (quantized.precision != precision) {
    throw std::runtime_error(model_dir.string() + " is a " + quantized.precision + " model, not " +
                             precision);
  }
  return quantized;
}

std::map<std::string, std::string> checkpoint_sha256(const fs::path& model_dir, std::ostream& log) {
  std::map<std::string, std::string> digests;
  for (const fs::directory_entry& e : fs::directory_iterator(model_dir)) {
    if (e.path().extension() != ".safetensors") continue;
    log << "hashing " << e.path().filename().string() << std::endl;
    digests[e.path().filename().string()] = io::sha256_file_hex(e.path());
  }
  if (digests.empty()) throw std::runtime_error(model_dir.string() + " holds no .safetensors file");
  return digests;
}

io::DeviceRecord device_record() {
  const DeviceInfo info = query_device(0);
  int runtime = 0;
  check_cuda(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
  return {.name = info.name,
          .driver = measure::Nvml().driver_version(),
          .cuda = std::to_string(runtime / 1000) + "." + std::to_string(runtime % 1000 / 10),
          .sm_count = info.sm_count};
}

void require_memory(const fs::path& model_dir, const model::ModelConfig& config,
                    const KvCacheSize& kv_size, int max_length, std::ostream& log) {
  if (max_length > config.max_position_embeddings) {
    throw std::runtime_error("a length of " + std::to_string(max_length) +
                             " tokens exceeds the model's " +
                             std::to_string(config.max_position_embeddings) + " positions");
  }
  const auto mib = [](std::size_t bytes) { return std::to_string(bytes >> 20) + " MiB"; };
  const std::size_t weights = model::model_weight_bytes(model_dir);
  const std::size_t kv = KvCache::bytes(config, kv_size);
  const std::size_t buffers = model::CausalLm::workspace_bytes(config, max_length);
  std::string cache = "KV cache for " + std::to_string(kv_size.sequences) + " x " +
                      std::to_string(kv_size.capacity) + " tokens";
  if (kv_size.branches > 0) {
    cache += " and " + std::to_string(kv_size.branches) + " side branches x " +
             std::to_string(kv_size.branch_capacity);
  }
  const std::string memory =
      "weights " + mib(weights) + ", " + cache + " " + mib(kv) + ", buffers " + mib(buffers);
  require_free_memory(weights + kv + buffers, "this run (" + memory + ")");
  log << "device memory: " << memory << "\n";
}

StoredTraces open_traces(const fs::path& traces_dir, const fs::path& spec_dir,
                         const fs::path& model_dir, std::optional<std::int64_t> max_queries,
                         std::ostream& log) {
  if (max_queries && *max_queries < 1) {
    throw std::runtime_error("the query limit must be at least 1");
  }
  if (const auto reason = unsupported_reason(query_device(0))) throw std::runtime_error(*reason);
  StoredTraces out{.dir = spelled_once(traces_dir), .set = io::read_traces(traces_dir)};
  io::TracesManifest& m = out.set.manifest;
  io::ManifestInput* spec = nullptr;
  for (io::ManifestInput& in : m.inputs) {
    if (in.kind == "runspec") spec = &in;
  }
  const std::string manifest = (traces_dir / "manifest.json").string();
  if (spec == nullptr) throw std::runtime_error(manifest + ": has no run spec among its inputs");
  if (!fs::exists(fs::path(spec->path) / "manifest.json")) {
    throw std::runtime_error(manifest + ": its run spec " + spec->path +
                             " is not here; run from the directory the traces were made from");
  }
  out.spec = io::read_run_spec(spec->path);
  if (out.spec.manifest_sha256 != spec->manifest_sha256) {
    throw std::runtime_error(manifest + ": its run spec " + spec->path +
                             " changed since the traces were made");
  }
  if (!spec_dir.empty()) {
    io::RunSpec other = io::read_run_spec(spec_dir);
    io::require_same_traces(out.spec, other);
    out.spec = std::move(other);
    spec->path = spelled_once(spec_dir).string();
    spec->manifest_sha256 = out.spec.manifest_sha256;
  }
  out.quantized = check_precision(m.precision, model_dir);
  check_model(out.spec, model_dir, out.quantized, log);
  for (const io::Query& q : out.spec.queries) out.prompts.emplace(q.query_id, q.prompt_ids);
  if (max_queries && static_cast<std::size_t>(*max_queries) < out.set.traces.size()) {
    out.set.traces.resize(static_cast<std::size_t>(*max_queries));
  }
  if (out.set.traces.empty()) throw std::runtime_error(traces_dir.string() + " has no traces");
  for (const io::TraceRecord& t : out.set.traces) {
    if (!out.prompts.contains(t.query_id)) {
      throw std::runtime_error(manifest + ": query " + std::to_string(t.query_id) +
                               " is not in its run spec");
    }
  }
  return out;
}

io::TracesManifest derived_manifest(const StoredTraces& traces, const fs::path& model_dir,
                                    std::ostream& log) {
  io::TracesManifest m = traces.set.manifest;
  if (checkpoint_sha256(model_dir, log) != m.checkpoint_sha256) {
    throw std::runtime_error("the weight files in " + model_dir.string() +
                             " are not the ones the traces were made with");
  }
  m.nanoinfer_commit = nanoinfer_commit();
  m.device = device_record();
  // Then the traces' own inputs: the run spec and, for a quantized model, the model.
  m.inputs.insert(m.inputs.begin(), {.kind = "traces",
                                     .path = traces.dir.string(),
                                     .manifest_sha256 = traces.set.manifest_sha256});
  return m;
}

void capture_graphs(model::CausalLm& model, KvCache& cache, int rows, std::ostream& log) {
  const auto start = std::chrono::steady_clock::now();
  const std::size_t bytes = model.capture_graphs(cache, rows);
  std::ostringstream seconds;  // Formatted here, so that `log` keeps its own settings.
  seconds << std::fixed << std::setprecision(1)
          << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  log << "CUDA graphs: " << model.cuda_graph_count() << " captured, for 1 to " << rows << " rows, "
      << (bytes >> 20) << " MiB, in " << seconds.str() << " s" << std::endl;
}

}  // namespace nanoinfer::runtime
