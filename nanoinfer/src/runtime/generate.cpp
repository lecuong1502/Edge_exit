#include "nanoinfer/runtime/generate.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "nanoinfer/device.h"
#include "nanoinfer/device_array.h"
#include "nanoinfer/io/json.h"
#include "nanoinfer/io/run_spec.h"
#include "nanoinfer/measure/meter.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/model/qwen2.h"
#include "nanoinfer/runtime/decode.h"
#include "nanoinfer/runtime/kv_cache.h"

namespace nanoinfer::runtime {

namespace {

namespace fs = std::filesystem;

// The main models share shapes (ADR-0007), so the wrong weights would load and run. A snapshot
// directory of the Hugging Face cache is named by its revision; another directory cannot be
// checked.
void check_model(const io::RunSpec& spec, const fs::path& model_dir, std::ostream& log) {
  const fs::path dir = fs::canonical(model_dir);
  if (dir.parent_path().filename() == "snapshots") {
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

// One line of outputs.jsonl.
void write_record(std::ostream& out, std::uint32_t query_id, const GenerateOptions& options,
                  const Generation& g) {
  io::JsonWriter w;
  w.begin_object().key("query_id").value(query_id).key("seed");
  if (options.seed) {
    w.value(*options.seed);
  } else {
    w.null();
  }
  w.key("output_ids").array(g.output_ids).key("sampled_logprobs").array(g.sampled_logprobs);
  if (options.logit_hashes) {
    w.key("logit_hashes").begin_array();
    for (const std::uint64_t h : g.logit_hashes) {
      char hex[17];
      std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
      w.value(std::string_view(hex, 16));
    }
    w.end_array();
  }
  w.key("finish_reason").value(finish_reason_name(g.finish_reason)).end_object();
  out << w.finish() << "\n" << std::flush;
}

// One line of measurements.jsonl (docs/SPEC.md §6.7).
void write_measurement(std::ostream& out, const io::Query& query, const GenerateOptions& options,
                       const Generation& g, const measure::QueryMeter& meter,
                       const measure::QueryMeter::Reading& r, std::ostream& log) {
  // A mean power far above the power limit cannot be real: the counter must have jumped. NVML's
  // counter once gave such a rate on the measurement GPU, with no CUDA context open.
  const double mean_power_mw = static_cast<double>(r.energy_mj) / (r.wall_ms / 1000);
  if (r.gpu.power_limit_mw && mean_power_mw > 1.5 * *r.gpu.power_limit_mw) {
    log << "warning: query " << query.query_id << ": the energy counter gives a mean power of "
        << static_cast<long long>(mean_power_mw / 1000) << " W, above the power limit of "
        << *r.gpu.power_limit_mw / 1000 << " W" << std::endl;
  }
  const measure::Measurement m{.query_id = query.query_id,
                               .seed = options.seed,
                               .prompt_tokens = static_cast<std::int64_t>(query.prompt_ids.size()),
                               .output_tokens = static_cast<std::int64_t>(g.output_ids.size()),
                               .time = r.time,
                               .wall_ms = r.wall_ms,
                               .energy_mj = r.energy_mj,
                               .idle_power_mw = meter.idle_power_mw(),
                               .gpu = r.gpu};
  out << measure::measurement_json(m) << "\n" << std::flush;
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
  if (options.measure && options.idle_window.count() <= 0) {
    throw std::runtime_error("the idle window of --measure must be positive");
  }
  const int batch = static_cast<int>(
      std::min<std::size_t>(static_cast<std::size_t>(options.batch), spec.queries.size()));
  const fs::path out_path = options.out_dir / "outputs.jsonl";
  const fs::path measurements_path = options.out_dir / "measurements.jsonl";
  for (const fs::path& p : {out_path, measurements_path}) {
    if (fs::exists(p)) throw std::runtime_error(p.string() + " exists already");
  }
  if (const auto reason = unsupported_reason(query_device(0))) throw std::runtime_error(*reason);
  check_model(spec, options.model_dir, log);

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
  const std::size_t weights = model::qwen2_weight_bytes(options.model_dir);
  const std::size_t kv = KvCache::bytes(config, kv_size);
  const std::size_t buffers = model::Qwen2::workspace_bytes(config, capacity);
  const std::string memory = "weights " + mib(weights) + ", KV cache for " + std::to_string(batch) +
                             " x " + std::to_string(capacity) + " tokens " + mib(kv) +
                             ", buffers " + mib(buffers);
  require_free_memory(weights + kv + buffers, "this run (" + memory + ")");
  log << "device memory: " << memory << "\n";

  // Every check has passed. Open the output before the slow weight upload, so a directory that
  // cannot be written fails in milliseconds rather than after it.
  fs::create_directories(options.out_dir);
  const fs::path partial_path = options.out_dir / "outputs.jsonl.partial";
  std::ofstream out(partial_path);
  if (!out) throw std::runtime_error("cannot write " + partial_path.string());
  const fs::path measurements_partial = options.out_dir / "measurements.jsonl.partial";
  std::ofstream measurements;
  if (options.measure) {
    measurements.open(measurements_partial);
    if (!measurements) throw std::runtime_error("cannot write " + measurements_partial.string());
  }

  log << "loading weights from " << options.model_dir.string() << std::endl;
  model::Qwen2 model(
      model::load_qwen2(options.model_dir), capacity,
      options.cuda_graphs ? model::Qwen2::Launch::kCudaGraphs : model::Qwen2::Launch::kDirect);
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
         << std::chrono::duration<double>(options.idle_window).count() << " s";
    log << line.str() << std::endl;
  }

  // Wall-clock time from the first prefill to the last token, after the graphs are captured. A
  // rough speed for the log only; measured runs time with CUDA events (docs/SPEC.md §4.3, §6.7).
  const auto start = std::chrono::steady_clock::now();
  std::int64_t tokens = 0;
  const std::size_t total = spec.queries.size();
  for (std::size_t first = 0; first < total; first += batch) {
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
    if (meter) {  // One query: --measure runs at batch 1.
      write_measurement(measurements, spec.queries[first], options, results[0], *meter,
                        meter->end(), log);
      if (!measurements) throw std::runtime_error("cannot write " + measurements_partial.string());
    }
    for (std::size_t k = 0; k < count; ++k) {
      tokens += static_cast<std::int64_t>(results[k].output_ids.size());
      write_record(out, spec.queries[first + k].query_id, options, results[k]);
      if (!out) throw std::runtime_error("cannot write " + partial_path.string());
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
  out.close();
  fs::rename(partial_path, out_path);
  if (options.measure) {
    measurements.close();
    fs::rename(measurements_partial, measurements_path);
  }
}

}  // namespace nanoinfer::runtime
