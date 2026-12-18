#include "nanoinfer/runtime/generate.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include "nanoinfer/device.h"
#include "nanoinfer/io/json.h"
#include "nanoinfer/io/run_spec.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/model/qwen2.h"
#include "nanoinfer/runtime/greedy.h"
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
  if (!options.greedy && spec.main_sampling.temperature != 0.0) {
    throw std::runtime_error(
        "the run spec samples its main sequences, which is not implemented yet; pass --greedy to "
        "decode greedily instead");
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
  // Each step refuses a length that the model or the device memory cannot take, naming the sizes.
  const int capacity = static_cast<int>(prompt + max_new);
  model::Qwen2Weights weights = model::load_qwen2(options.model_dir);
  const std::size_t weight_bytes = weights.storage.allocated_bytes();
  KvCache cache(weights.config, {.capacity = capacity});
  model::Qwen2 model(std::move(weights), capacity);
  log << "device memory: weights " << (weight_bytes >> 20) << " MiB, KV cache "
      << (KvCache::bytes(model.config(), {.capacity = capacity}) >> 20) << " MiB, buffers "
      << (model::Qwen2::workspace_bytes(model.config(), capacity) >> 20) << " MiB\n";

  fs::create_directories(options.out_dir);
  const fs::path partial_path = options.out_dir / "outputs.jsonl.partial";
  std::ofstream out(partial_path);
  for (std::size_t i = 0; i < spec.queries.size(); ++i) {
    const io::Query& q = spec.queries[i];
    const Generation g =
        greedy_decode(model, cache, cache.main(0), q.prompt_ids, spec.eos_ids, max_new);
    io::JsonWriter w;
    w.begin_object().key("query_id").value(q.query_id).key("output_ids").array(g.output_ids);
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
