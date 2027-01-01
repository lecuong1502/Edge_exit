#include "nanoinfer/runtime/signals.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "nanoinfer/device_array.h"
#include "nanoinfer/io/output_dir.h"
#include "nanoinfer/kernels/softmax_entropy.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/model/device_weights.h"
#include "run_setup.h"

namespace nanoinfer::runtime {

namespace {

using kernels::Bf16;
using kernels::kMaxRows;
using signals::Checkpoint;
using signals::CheckpointRule;

struct NamedExtractor {
  std::string name;
  std::unique_ptr<signals::SignalExtractor> extractor;
};

// Where a trace's checkpoints are: one list per extractor, and those of the hidden states.
struct Plan {
  std::int64_t last_exit_pos = 0;
  std::vector<std::vector<Checkpoint>> checkpoints;
  std::vector<Checkpoint> hidden;
  std::int64_t end = 0;  // The output tokens to run: up to the last checkpoint.
};

// What the main sequence gives at every checkpoint as it is run again.
struct MainOutputs {
  std::vector<float> entropy;               // By position; NaN where no extractor reads it.
  std::map<int, std::vector<Bf16>> hidden;  // By layer: one row per hidden checkpoint.
};

// Runs the main sequence of a trace, and collects what its checkpoints read.
class MainPass {
 public:
  MainPass(model::CausalLm& model, KvCache& cache)
      : model_(model),
        cache_(cache),
        vocab_(static_cast<int>(model.config().vocab_size)),
        scratch_(kernels::softmax_entropy_scratch_size(vocab_, kMaxRows)),
        lse_(kMaxRows),
        entropy_(kMaxRows) {}

  // `ids` is the prompt and the output tokens to run. `entropy_at` holds the positions whose
  // entropy is read.
  MainOutputs run(KvCache::Sequence s, std::span<const std::int32_t> ids, std::int64_t prompt,
                  const std::set<std::int64_t>& entropy_at, std::span<const Checkpoint> hidden_at,
                  std::span<const int> layers) {
    MainOutputs out;
    const auto size = static_cast<std::int64_t>(ids.size());
    out.entropy.assign(static_cast<std::size_t>(size - prompt + 1),
                       std::numeric_limits<float>::quiet_NaN());
    auto next_hidden = hidden_at.begin();
    for (std::int64_t first = 0; first < size; first += kMaxRows) {
      const auto rows = std::min<std::int64_t>(kMaxRows, size - first);
      model_.forward(cache_, s, ids.subspan(first, rows), static_cast<int>(first));
      // Row r is the last token before position r + base.
      const std::int64_t base = first - prompt + 1;
      const auto begin = entropy_at.lower_bound(base), end = entropy_at.lower_bound(base + rows);
      if (begin != end) read_entropy(*begin - base, *std::prev(end) - base, base, out.entropy);
      const auto hidden_end = std::find_if(next_hidden, hidden_at.end(), [&](const Checkpoint& c) {
        return c.position >= base + rows;
      });
      if (next_hidden != hidden_end) {
        for (const int layer : layers) {
          read_hidden(layer, rows, base, {next_hidden, hidden_end}, out.hidden[layer]);
        }
      }
      next_hidden = hidden_end;
    }
    return out;
  }

 private:
  void read_entropy(std::int64_t first_row, std::int64_t last_row, std::int64_t base,
                    std::vector<float>& out) {
    const int rows = static_cast<int>(last_row - first_row) + 1;
    const float* logits = model_.logits(static_cast<int>(first_row), rows);
    kernels::softmax_entropy(logits, vocab_, rows, scratch_.get(), lse_.get(), entropy_.get(),
                             nullptr);
    float* host = out.data() + base + first_row;
    check_cuda(cudaMemcpy(host, entropy_.get(), rows * sizeof(float), cudaMemcpyDeviceToHost),
               "reading the entropies");
    if (!std::all_of(host, host + rows, [](float h) { return std::isfinite(h); })) {
      throw std::runtime_error("the logits near position " + std::to_string(base + first_row) +
                               " contain a NaN or +inf, or no finite value");
    }
  }

  void read_hidden(int layer, std::int64_t rows, std::int64_t base,
                   std::span<const Checkpoint> checkpoints, std::vector<Bf16>& out) {
    const auto width = static_cast<std::size_t>(model_.config().hidden_size);
    std::vector<Bf16> all(static_cast<std::size_t>(rows) * width);
    check_cuda(cudaMemcpy(all.data(), model_.hidden(layer), all.size() * sizeof(Bf16),
                          cudaMemcpyDeviceToHost),
               "reading the hidden states");
    for (const Checkpoint& c : checkpoints) {
      const auto row = all.begin() + static_cast<std::ptrdiff_t>((c.position - base) * width);
      out.insert(out.end(), row, row + static_cast<std::ptrdiff_t>(width));
    }
  }

  model::CausalLm& model_;
  KvCache& cache_;
  int vocab_;
  DeviceArray<double> scratch_;
  DeviceArray<float> lse_, entropy_;
};

std::vector<NamedExtractor> make_extractors(std::vector<std::string> names,
                                            const signals::ExtractorRegistry& registry,
                                            const io::RunSpec& spec) {
  std::ranges::sort(names);  // So that the order they are given in changes no file.
  if (std::ranges::adjacent_find(names) != names.end()) {
    throw std::runtime_error("an extractor is given twice");
  }
  std::vector<NamedExtractor> out;
  for (const std::string& name : names) {
    const auto it = registry.find(name);
    if (it == registry.end()) {
      std::string known;
      for (const auto& [k, make] : registry) known += (known.empty() ? "" : ", ") + k;
      throw std::runtime_error("there is no extractor '" + name + "'; there are: " + known);
    }
    out.push_back({name, it->second(spec)});
  }
  return out;
}

void check_options(const SignalsOptions& o) {
  if (o.extractors.empty() && o.hidden_layers.empty()) {
    throw std::runtime_error("there is nothing to compute: no extractors, and no hidden states");
  }
  if (o.hidden_layers.empty() != o.hidden_at.empty()) {
    throw std::runtime_error("storing hidden states needs both layers and checkpoints");
  }
  if (o.batch < 1 || o.batch > kMaxRows) {
    throw std::runtime_error("the batch size must be 1 to " + std::to_string(kMaxRows) + ", not " +
                             std::to_string(o.batch));
  }
}

std::string hidden_file(int layer) { return "hidden/" + std::to_string(layer) + ".bf16.bin"; }

}  // namespace

void signals(const SignalsOptions& options, std::ostream& log,
             const signals::ExtractorRegistry& registry) {
  check_options(options);
  const StoredTraces stored = open_traces(options.traces_dir, options.spec_dir, options.model_dir,
                                          options.max_queries, log);
  const io::RunSpec& spec = stored.spec;
  const std::vector<NamedExtractor> extractors =
      make_extractors(options.extractors, registry, spec);
  const std::set<int> layer_set(options.hidden_layers.begin(), options.hidden_layers.end());
  const std::vector<int> layers(layer_set.begin(), layer_set.end());
  const model::ModelConfig config = model::load_model_config(options.model_dir);
  std::optional<CheckpointRule> hidden_rule;
  if (!layers.empty()) {
    if (spec.split != "dev" && spec.split != "train") {
      throw std::runtime_error("hidden states are stored only for a dev or train split, not '" +
                               spec.split + "' (ADR-0005)");
    }
    if (layers.front() < 0 || layers.back() > config.num_layers) {
      throw std::runtime_error("the model has hidden states 0 to " +
                               std::to_string(config.num_layers));
    }
    hidden_rule = signals::parse_checkpoint_rule(options.hidden_at);
  }

  // Every trace's checkpoints first: they need no model, and say how much of each trace to run.
  std::vector<Plan> plans;
  std::int64_t longest = 1;
  for (const io::TraceRecord& t : stored.set.traces) {
    Plan p;
    p.last_exit_pos = io::last_exit_pos(t.output_ids, spec.think_end_ids);
    const auto place = [&](const CheckpointRule& rule) {
      auto out = signals::place_checkpoints(rule, spec, t.output_ids, p.last_exit_pos);
      if (!out.empty()) p.end = std::max(p.end, out.back().position);
      return out;
    };
    for (const NamedExtractor& e : extractors) {
      p.checkpoints.push_back(place(e.extractor->checkpoints()));
    }
    if (hidden_rule) p.hidden = place(*hidden_rule);
    const auto prompt = static_cast<std::int64_t>(stored.prompts.at(t.query_id).size());
    longest = std::max(longest, prompt + p.end);
    plans.push_back(std::move(p));
  }

  std::int64_t branch = 0;
  bool decodes = false;
  for (const NamedExtractor& e : extractors) {
    for (const signals::BranchUse& use : e.extractor->side_branches()) {
      if (!use.kind) {  // Only runs a probe prompt.
        branch = std::max(branch, std::ssize(spec.probe_prompts.at(use.variant)));
        continue;
      }
      decodes = true;
      require_branch_seed(spec, *use.kind, stored.set.manifest.seed);
      branch = std::max(branch, branch_tokens(spec, *use.kind, use.variant));
    }
  }
  const KvCacheSize kv_size{.capacity = static_cast<int>(longest),
                            .branches = decodes ? options.batch : (branch > 0 ? 1 : 0),
                            .branch_capacity = static_cast<int>(branch)};
  const int max_length = static_cast<int>(longest + branch);
  require_memory(options.model_dir, config, kv_size, max_length, log);

  std::vector<std::string> files = {"trace_index.jsonl"}, binaries, names;
  for (const NamedExtractor& e : extractors) {
    names.push_back(e.name);
    files.push_back("signals/" + e.name + ".jsonl");
  }
  if (!layers.empty()) files.push_back("hidden/index.jsonl");
  for (const int layer : layers) binaries.push_back(hidden_file(layer));
  const bool may_resume = layers.empty();
  // The output directory's own checks, before the half minute of hashing the weights below.
  std::vector<std::string> all_files = files;
  all_files.insert(all_files.end(), binaries.begin(), binaries.end());
  io::OutputDir::check(options.out_dir, all_files, may_resume);
  const io::TracesManifest manifest = derived_manifest(stored, options.model_dir, log);
  std::vector<std::uint32_t> query_ids;
  for (const io::TraceRecord& t : stored.set.traces) query_ids.push_back(t.query_id);
  io::OutputDir out(
      options.out_dir,
      [&](std::string_view created_at, const std::map<std::string, std::string>& digests) {
        return io::signals_manifest_json(manifest, names, created_at, digests);
      },
      files, query_ids, may_resume, binaries);
  const std::size_t total = query_ids.size();
  if (out.resumed() > 0) {
    log << "resuming after " << out.resumed() << " of " << total << " traces" << std::endl;
  }

  log << "loading weights from " << options.model_dir.string() << std::endl;
  model::CausalLm model(model::load_model(options.model_dir), max_length,
                        options.cuda_graphs ? model::CausalLm::Launch::kCudaGraphs
                                            : model::CausalLm::Launch::kDirect);
  model.keep_hidden(layers);
  KvCache cache(model.config(), kv_size);
  // Only side branches decode; the main sequence runs as prefill, which uses no graph.
  if (options.cuda_graphs && decodes) capture_graphs(model, cache, options.batch, log);
  MainPass main_pass(model, cache);

  const auto start = std::chrono::steady_clock::now();
  std::int64_t hidden_rows = 0;
  for (std::size_t i = out.resumed(); i < total; ++i) {
    const io::TraceRecord& t = stored.set.traces[i];
    const Plan& plan = plans[i];
    std::vector<std::int32_t> ids = stored.prompts.at(t.query_id);
    const MainSequence main{.sequence = cache.main(0),
                            .prompt_tokens = static_cast<std::int64_t>(ids.size()),
                            .query_id = t.query_id,
                            .seed = t.seed};
    ids.insert(ids.end(), t.output_ids.begin(), t.output_ids.begin() + plan.end);
    std::set<std::int64_t> entropy_at;
    for (std::size_t e = 0; e < extractors.size(); ++e) {
      if (!extractors[e].extractor->reads_next_token_entropy()) continue;
      for (const Checkpoint& c : plan.checkpoints[e]) entropy_at.insert(c.position);
    }
    const MainOutputs outputs =
        main_pass.run(main.sequence, ids, main.prompt_tokens, entropy_at, plan.hidden, layers);

    std::vector<std::string> records = {
        signals::trace_index_json(t.query_id, t.seed, plan.last_exit_pos)};
    signals::ProbeCost cost;
    std::size_t checkpoints = 0;
    for (std::size_t e = 0; e < extractors.size(); ++e) {
      signals::TraceProbe probe(model, cache, spec, main, outputs.entropy, options.batch);
      const auto values = extractors[e].extractor->extract(probe, plan.checkpoints[e]);
      records.push_back(signals::signal_json(t.query_id, t.seed,
                                             extractors[e].extractor->checkpoints().kind,
                                             plan.checkpoints[e], values, probe.cost()));
      cost.tokens += probe.cost().tokens;
      checkpoints += plan.checkpoints[e].size();
    }
    if (hidden_rule) {
      records.push_back(signals::hidden_index_json(t.query_id, t.seed, hidden_rule->kind,
                                                   plan.hidden, hidden_rows, config.hidden_size));
      hidden_rows += static_cast<std::int64_t>(plan.hidden.size());
      for (std::size_t l = 0; l < layers.size(); ++l) {
        const auto rows = outputs.hidden.find(layers[l]);  // Absent without checkpoints.
        if (rows != outputs.hidden.end()) {
          out.write_binary(l, std::as_bytes(std::span(rows->second)));
        }
      }
    }
    out.write_records(records);
    log << "[" << i + 1 << "/" << total << "] query " << t.query_id << ": " << plan.end
        << " tokens, " << checkpoints << " checkpoints, " << cost.tokens << " probe tokens"
        << std::endl;
  }
  out.commit();
  std::ostringstream seconds;  // Formatted here, so that `log` keeps its own settings.
  seconds << std::fixed << std::setprecision(1)
          << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  log << "signals of " << total - out.resumed() << " traces in " << seconds.str() << " s"
      << std::endl;
}

}  // namespace nanoinfer::runtime
