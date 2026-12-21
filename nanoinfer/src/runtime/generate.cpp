#include "nanoinfer/runtime/generate.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "nanoinfer/commit.h"
#include "nanoinfer/device.h"
#include "nanoinfer/device_array.h"
#include "nanoinfer/io/json.h"
#include "nanoinfer/io/manifest.h"
#include "nanoinfer/io/run_spec.h"
#include "nanoinfer/io/sha256.h"
#include "nanoinfer/io/trace.h"
#include "nanoinfer/io/trace_dir.h"
#include "nanoinfer/measure/meter.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/decode.h"
#include "nanoinfer/runtime/kv_cache.h"

namespace nanoinfer::runtime {

namespace {

namespace fs = std::filesystem;

// The main models share shapes (ADR-0007), so the wrong weights would load and run. A quantized
// model's manifest names the model it was made from. A snapshot directory of the Hugging Face cache
// is named by its revision; another directory cannot be checked.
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

// Checks that the weights are of the precision asked for, and reads a quantized model's manifest;
// nullopt for BF16.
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

// The SHA-256 of each weight file of the model, which the manifest records (docs/SPEC.md §6.1).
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

// The device the traces are made on (docs/SPEC.md §6.1): CUDA device 0, the one the engine uses.
io::DeviceRecord device_record() {
  const DeviceInfo info = query_device(0);
  int runtime = 0;
  check_cuda(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
  return {.name = info.name,
          .driver = measure::Nvml().driver_version(),
          .cuda = std::to_string(runtime / 1000) + "." + std::to_string(runtime % 1000 / 10),
          .sm_count = info.sm_count};
}

// One line of measurements.jsonl (docs/SPEC.md §6.7).
std::string measurement_record(const io::Query& query, const GenerateOptions& options,
                               const Generation& g, double idle_power_mw, const measure::Reading& r,
                               std::ostream& log) {
  if (const auto mw = measure::impossible_mean_power_mw(r)) {
    // Seen once on the measurement GPU, with no CUDA context open (observed, not logged).
    log << "warning: query " << query.query_id << ": the energy counter gives a mean power of "
        << static_cast<long long>(*mw / 1000) << " W, above 1.5 times the power limit of "
        << *r.gpu.power_limit_mw / 1000 << " W; it must have jumped" << std::endl;
  }
  return measure::measurement_json(
      {.query_id = query.query_id,
       .seed = options.seed,
       .prompt_tokens = static_cast<std::int64_t>(query.prompt_ids.size()),
       .output_tokens = static_cast<std::int64_t>(g.output_ids.size()),
       .idle_power_mw = idle_power_mw,
       .reading = r});
}

}  // namespace

void generate(const GenerateOptions& options, std::ostream& log) {
  io::RunSpec spec = io::read_run_spec(options.spec_dir);
  const bool sampled = !options.greedy && spec.main_sampling.temperature != 0.0;
  if (sampled && !options.seed) {
    throw std::runtime_error(
        "the run spec samples its main sequences: pass --seed, or --greedy to decode greedily");
  }
  DecodeOptions settings;
  settings.seed = options.seed.value_or(0);
  if (sampled) {
    settings.sampling = {.temperature = static_cast<float>(spec.main_sampling.temperature),
                         .top_p = static_cast<float>(spec.main_sampling.top_p),
                         .top_k = static_cast<std::int32_t>(spec.main_sampling.top_k)};
  }
  const std::int64_t max_new = options.max_new_tokens.value_or(spec.main_sampling.max_new_tokens);
  if (max_new < 1) throw std::runtime_error("the token limit must be at least 1");
  if (options.max_queries) {
    if (*options.max_queries < 1) throw std::runtime_error("the query limit must be at least 1");
    spec.queries.resize(std::min(spec.queries.size(), std::size_t(*options.max_queries)));
  }
  if (spec.queries.empty()) throw std::runtime_error("the run spec has no queries");
  if (options.batch < 1 || options.batch > kernels::kMaxRows) {
    throw std::runtime_error("the batch size must be 1 to " + std::to_string(kernels::kMaxRows) +
                             ", not " + std::to_string(options.batch));
  }
  if (options.measure && options.batch != 1) {
    throw std::runtime_error(
        "--measure needs --batch 1: online runs are measured one query at a time");
  }
  if (options.measure && options.logit_hashes) {
    throw std::runtime_error(
        "--measure cannot take --logit-hashes: logit hashes never run on a measured path");
  }
  if (options.measure && options.idle_window.count() <= 0) {
    throw std::runtime_error("the idle window of --measure must be positive");
  }
  const int batch = static_cast<int>(
      std::min<std::size_t>(static_cast<std::size_t>(options.batch), spec.queries.size()));
  // traces.jsonl first: what each query writes, one line per file, in this order.
  std::vector<std::string> files = {"traces.jsonl"};
  if (options.logit_hashes) files.push_back("logit_hashes.jsonl");
  if (options.measure) files.push_back("measurements.jsonl");
  if (const auto reason = unsupported_reason(query_device(0))) throw std::runtime_error(*reason);
  const std::optional<io::QuantizedModel> quantized =
      check_precision(options.precision, options.model_dir);
  check_model(spec, options.model_dir, quantized, log);

  std::size_t longest = 0;
  for (const io::Query& q : spec.queries) longest = std::max(longest, q.prompt_ids.size());
  constexpr std::int64_t kMaxCapacity = std::numeric_limits<int>::max();
  const auto prompt = static_cast<std::int64_t>(longest);
  if (prompt > kMaxCapacity || max_new > kMaxCapacity - prompt) {
    throw std::runtime_error("the token limit is too large");
  }
  // Fail before the slow weight upload if the whole run cannot fit (docs/SPEC.md §4.5).
  const int capacity = static_cast<int>(prompt + max_new);
  const KvCacheSize kv_size{.sequences = batch, .capacity = capacity};
  const model::ModelConfig config = model::load_model_config(options.model_dir);
  if (capacity > config.max_position_embeddings) {
    throw std::runtime_error("a prompt of " + std::to_string(prompt) + " tokens and " +
                             std::to_string(max_new) + " new tokens exceed the model's " +
                             std::to_string(config.max_position_embeddings) + " positions");
  }
  auto mib = [](std::size_t bytes) { return std::to_string(bytes >> 20) + " MiB"; };
  const std::size_t weights = model::model_weight_bytes(options.model_dir);
  const std::size_t kv = KvCache::bytes(config, kv_size);
  const std::size_t buffers = model::CausalLm::workspace_bytes(config, capacity);
  const std::string memory = "weights " + mib(weights) + ", KV cache for " + std::to_string(batch) +
                             " x " + std::to_string(capacity) + " tokens " + mib(kv) +
                             ", buffers " + mib(buffers);
  require_free_memory(weights + kv + buffers, "this run (" + memory + ")");
  log << "device memory: " << memory << "\n";
  // A measured run cannot resume: its two parts would be measured in different conditions.
  const bool may_resume = !options.measure;
  // The output directory's own checks, before the half minute of hashing the weights below.
  io::TraceDir::check(options.out_dir, files, may_resume);

  // Every cheap check has passed. Describe the traces, then open the output (or find the run it
  // resumes) before the slow weight upload, so that an interrupted run with other settings fails
  // before it.
  const std::map<std::string, std::string> weight_digests =
      checkpoint_sha256(options.model_dir, log);
  std::vector<io::ManifestInput> inputs = {{.kind = "runspec",
                                            .path = options.spec_dir.string(),
                                            .manifest_sha256 = spec.manifest_sha256}};
  if (quantized) {
    if (weight_digests != quantized->checkpoint_sha256) {
      throw std::runtime_error("the weight files in " + options.model_dir.string() +
                               " are not the ones its manifest lists");
    }
    inputs.push_back({.kind = "quantized_model",
                      .path = options.model_dir.string(),
                      .manifest_sha256 = quantized->manifest_sha256});
  }
  const io::TracesManifest manifest{
      .nanoinfer_commit = std::string(nanoinfer_commit()),
      .model_id = spec.model_id,
      .model_revision = spec.model_revision,
      .precision = options.precision,
      .lm_head_dtype = "bf16",  // The only dtype the weight check accepts, tied or not.
      .checkpoint_sha256 = weight_digests,
      .benchmark = spec.benchmark,
      .split = spec.split,
      .seed = options.seed,
      // What decoding used, as the run spec writes it: greedy has no temperature, top-p, or top-k.
      .sampling = sampled ? io::Sampling{.temperature = spec.main_sampling.temperature,
                                         .top_p = spec.main_sampling.top_p,
                                         .top_k = spec.main_sampling.top_k,
                                         .max_new_tokens = max_new}
                          : io::Sampling{.max_new_tokens = max_new},
      .device = device_record(),
      .inputs = inputs};
  std::vector<std::uint32_t> query_ids;
  for (const io::Query& q : spec.queries) query_ids.push_back(q.query_id);
  io::TraceDir out(options.out_dir, manifest, files, query_ids, may_resume);
  const std::size_t total = spec.queries.size();
  if (out.resumed() > 0) {
    log << "resuming after " << out.resumed() << " of " << total << " queries" << std::endl;
  }

  log << "loading weights from " << options.model_dir.string() << std::endl;
  model::CausalLm model(model::load_model(options.model_dir), capacity,
                        options.cuda_graphs ? model::CausalLm::Launch::kCudaGraphs
                                            : model::CausalLm::Launch::kDirect);
  KvCache cache(model.config(), kv_size);
  if (options.cuda_graphs) {  // All of them now, so that a lack of memory shows at once.
    const std::size_t bytes = model.capture_graphs(cache, batch);
    log << "CUDA graphs: " << model.cuda_graph_count() << " captured, for 1 to " << batch
        << " rows, " << mib(bytes) << std::endl;
  } else {
    log << "CUDA graphs: off" << std::endl;
  }

  std::optional<measure::QueryMeter> meter;
  if (options.measure) {
    meter.emplace(options.idle_window);
    std::ostringstream line;  // Formatted here, so that `log` keeps its own settings.
    line << std::fixed << std::setprecision(2) << "measuring on " << meter->nvml().device_name()
         << ", driver " << meter->nvml().driver_version() << ": idle power "
         << meter->idle_power_mw() / 1000 << " W over "
         << std::chrono::duration<double>(options.idle_window).count()
         << " s, after as long to settle";
    log << line.str() << std::endl;
  }

  // Wall-clock time from the first prefill to the last token, after the graphs are captured. A
  // rough speed for the log only; measured runs time with CUDA events (docs/SPEC.md §4.3, §6.7).
  const auto start = std::chrono::steady_clock::now();
  std::int64_t tokens = 0;
  for (std::size_t first = out.resumed(); first < total; first += batch) {
    const std::size_t count = std::min<std::size_t>(batch, total - first);
    std::vector<Slot> slots;
    for (std::size_t k = 0; k < count; ++k) {
      const io::Query& q = spec.queries[first + k];
      DecodeOptions o = settings;
      o.query_id = q.query_id;
      slots.push_back({cache.main(static_cast<int>(k)), q.prompt_ids, o});
    }
    if (meter) meter->begin();
    const std::vector<Generation> results =
        decode_batch(model, cache, slots, spec.eos_ids, max_new, options.logit_hashes,
                     meter ? &meter->timer() : nullptr);
    std::string measurement;  // One query: --measure runs at batch 1.
    if (meter) {
      measurement = measurement_record(spec.queries[first], options, results[0],
                                       meter->idle_power_mw(), meter->end(), log);
    }
    for (std::size_t k = 0; k < count; ++k) {
      const io::Query& q = spec.queries[first + k];
      const Generation& g = results[k];
      tokens += static_cast<std::int64_t>(g.output_ids.size());
      // One line per file, in the order of `files`.
      std::vector<std::string> records = {
          io::trace_json({.query_id = q.query_id,
                          .seed = options.seed,
                          .output_ids = g.output_ids,
                          .sampled_logprobs = g.sampled_logprobs,
                          .finish_reason = finish_reason_name(g.finish_reason),
                          .think_end_pos = io::think_end_pos(g.output_ids, spec.think_end_ids)})};
      if (options.logit_hashes) {
        records.push_back(io::logit_hashes_json(q.query_id, options.seed, g.logit_hashes));
      }
      if (meter) records.push_back(measurement);
      out.write_records(records);
      log << "[" << first + k + 1 << "/" << total << "] query " << spec.queries[first + k].query_id
          << ": " << results[k].output_ids.size() << " tokens, "
          << finish_reason_name(results[k].finish_reason) << std::endl;
    }
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::ostringstream speed;  // Formatted here, so that `log` keeps its own settings.
  speed << std::fixed << std::setprecision(1) << seconds << " s, " << tokens / seconds;
  log << "generated " << tokens << " tokens in " << speed.str() << " tokens/s" << std::endl;
  out.commit();
}

}  // namespace nanoinfer::runtime
