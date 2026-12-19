#include "nanoinfer/runtime/generate.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include "nanoinfer/device.h"
#include "nanoinfer/device_array.h"
#include "nanoinfer/io/json.h"
#include "nanoinfer/io/run_spec.h"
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
  const fs::path out_path = options.out_dir / "outputs.jsonl";
  if (fs::exists(out_path)) throw std::runtime_error(out_path.string() + " exists already");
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
  const KvCacheSize kv_size{.capacity = capacity};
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
  const std::string memory = "weights " + mib(weights) + ", KV cache for " +
                             std::to_string(capacity) + " tokens " + mib(kv) + ", buffers " +
                             mib(buffers);
  require_free_memory(weights + kv + buffers, "this run (" + memory + ")");
  log << "device memory: " << memory << "\n";

  model::Qwen2 model(model::load_qwen2(options.model_dir), capacity);
  KvCache cache(model.config(), kv_size);

  fs::create_directories(options.out_dir);
  const fs::path partial_path = options.out_dir / "outputs.jsonl.partial";
  std::ofstream out(partial_path);
  for (std::size_t i = 0; i < spec.queries.size(); ++i) {
    const io::Query& q = spec.queries[i];
    settings.query_id = q.query_id;
    const Generation g =
        decode(model, cache, cache.main(0), q.prompt_ids, spec.eos_ids, max_new, settings);
    io::JsonWriter w;
    w.begin_object().key("query_id").value(q.query_id).key("seed");
    if (options.seed) {
      w.value(*options.seed);
    } else {
      w.null();
    }
    w.key("output_ids").array(g.output_ids).key("sampled_logprobs").array(g.sampled_logprobs);
    w.key("finish_reason").value(finish_reason_name(g.finish_reason)).end_object();
    out << w.finish() << "\n" << std::flush;
    if (!out) throw std::runtime_error("cannot write " + partial_path.string());
    log << "[" << i + 1 << "/" << spec.queries.size() << "] query " << q.query_id << ": "
        << g.output_ids.size() << " tokens, " << finish_reason_name(g.finish_reason) << std::endl;
  }
  out.close();
  fs::rename(partial_path, out_path);
}

}  // namespace nanoinfer::runtime
