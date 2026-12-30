#include "nanoinfer/runtime/answers.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/io/answers.h"
#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/side_branches.h"
#include "nanoinfer/signals/checkpoints.h"
#include "run_setup.h"

namespace nanoinfer::runtime {

namespace {

using io::AnswerKey;

void check_options(const AnswersOptions& o) {
  if (o.requests.empty() == !o.step_stride) {
    throw std::runtime_error("answers needs either a requests file or a stride of steps");
  }
  if (o.step_stride && *o.step_stride < 1) {
    throw std::runtime_error("the stride of steps must be at least 1");
  }
  if (o.max_queries && !o.step_stride) {
    throw std::runtime_error("a query limit is only for a stride of steps");
  }
  if (o.batch < 1 || o.batch > kernels::kMaxRows) {
    throw std::runtime_error("the batch size must be 1 to " + std::to_string(kernels::kMaxRows) +
                             ", not " + std::to_string(o.batch));
  }
}

// What to answer, by query.
std::map<std::uint32_t, std::vector<AnswerKey>> requested(const AnswersOptions& options,
                                                          const StoredTraces& stored) {
  std::map<std::uint32_t, const io::TraceRecord*> traces;
  for (const io::TraceRecord& t : stored.set.traces) traces[t.query_id] = &t;
  const auto last = [&](const io::TraceRecord& t) {
    return io::last_exit_pos(t.output_ids, stored.spec.think_end_ids);
  };
  std::map<std::uint32_t, std::vector<AnswerKey>> out;
  if (options.step_stride) {
    const auto stride = static_cast<std::size_t>(*options.step_stride);
    for (const auto& [query_id, t] : traces) {
      const auto steps = signals::place_checkpoints({.kind = signals::CheckpointKind::kStep},
                                                    stored.spec, t->output_ids, last(*t));
      for (std::size_t i = 0; i < steps.size(); i += stride) {
        out[query_id].push_back({.query_id = query_id,
                                 .position = steps[i].position,
                                 .exit_suffix_id = options.exit_suffix_id});
      }
    }
    return out;
  }
  for (const AnswerKey& k : io::read_answer_requests(options.requests)) {
    const auto refuse = [&](const std::string& why) {
      throw std::runtime_error(options.requests.string() + ": query " + std::to_string(k.query_id) +
                               " at position " + std::to_string(k.position) + ": " + why);
    };
    const auto t = traces.find(k.query_id);
    if (t == traces.end()) refuse("it has no trace");
    if (const std::int64_t end = last(*t->second); k.position > end) {
      refuse("a method can exit only up to " + std::to_string(end));
    }
    out[k.query_id].push_back(k);
  }
  return out;
}

}  // namespace

void answers(const AnswersOptions& options, std::ostream& log) {
  check_options(options);
  const StoredTraces stored =
      open_traces(options.traces_dir, options.model_dir, options.max_queries, log);
  const io::RunSpec& spec = stored.spec;
  constexpr auto kKind = io::BranchKind::kExitAnswer;
  auto wanted = requested(options, stored);

  std::int64_t longest = 1, branch = 1;
  for (const auto& [query_id, keys] : wanted) {
    const auto prompt = static_cast<std::int64_t>(stored.prompts.at(query_id).size());
    for (const AnswerKey& k : keys) {
      longest = std::max(longest, prompt + k.position);
      branch = std::max(branch, branch_tokens(spec, kKind, k.exit_suffix_id));
    }
  }
  const model::ModelConfig config = model::load_model_config(options.model_dir);
  if (longest + branch > config.max_position_embeddings) {
    throw std::runtime_error("the longest prefix and exit answer exceed the model's positions");
  }
  const KvCacheSize kv_size{.capacity = static_cast<int>(longest),
                            .branches = options.batch,
                            .branch_capacity = static_cast<int>(branch)};
  const int max_length = static_cast<int>(longest + branch);
  require_memory(options.model_dir, config, kv_size, max_length, log);

  io::TracesManifest manifest = derived_manifest(stored, options.model_dir, log);
  manifest.sampling = spec.side_branches.at(kKind).sampling;
  io::AnswerCache cached(
      options.out_dir,
      [manifest](std::string_view created_at, const std::map<std::string, std::string>& files) {
        return io::answers_manifest_json(manifest, created_at, files);
      });
  std::size_t asked = 0, left = 0;
  for (auto& [query_id, keys] : wanted) {
    asked += keys.size();
    std::erase_if(keys, [&](const AnswerKey& k) { return cached.contains(k); });
    left += keys.size();
  }
  std::erase_if(wanted, [](const auto& entry) { return entry.second.empty(); });
  log << asked << " exit answers asked for, " << asked - left << " of them cached" << std::endl;
  if (left == 0) {
    cached.commit();  // An interrupted run may have had only this left to do.
    return;
  }

  log << "loading weights from " << options.model_dir.string() << std::endl;
  model::CausalLm model(model::load_model(options.model_dir), max_length,
                        options.cuda_graphs ? model::CausalLm::Launch::kCudaGraphs
                                            : model::CausalLm::Launch::kDirect);
  KvCache cache(model.config(), kv_size);
  if (options.cuda_graphs) capture_graphs(model, cache, options.batch, log);

  const auto start = std::chrono::steady_clock::now();
  std::int64_t tokens = 0;
  std::size_t done = 0;
  for (const io::TraceRecord& t : stored.set.traces) {
    const auto entry = wanted.find(t.query_id);
    if (entry == wanted.end()) continue;
    const std::vector<AnswerKey>& keys = entry->second;  // In key order: by position.
    std::vector<std::int32_t> ids = stored.prompts.at(t.query_id);
    const MainSequence main{.sequence = cache.main(0),
                            .prompt_tokens = static_cast<std::int64_t>(ids.size()),
                            .query_id = t.query_id,
                            .seed = t.seed};
    ids.insert(ids.end(), t.output_ids.begin(), t.output_ids.begin() + keys.back().position);
    const std::span<const std::int32_t> all(ids);
    for (std::size_t first = 0; first < all.size(); first += kernels::kMaxRows) {
      const auto rows = std::min<std::size_t>(kernels::kMaxRows, all.size() - first);
      model.forward(cache, main.sequence, all.subspan(first, rows), static_cast<int>(first));
    }
    // One batch at a time, so that a run that stops keeps the batches it finished.
    std::int64_t query_tokens = 0;
    for (std::size_t first = 0; first < keys.size(); first += options.batch) {
      const auto count = std::min<std::size_t>(options.batch, keys.size() - first);
      std::vector<Fork> forks;
      for (std::size_t i = first; i < first + count; ++i) {
        forks.push_back({.position = keys[i].position, .variant = keys[i].exit_suffix_id});
      }
      const auto results =
          decode_side_branches(model, cache, main, spec, kKind, forks, options.batch);
      for (std::size_t i = 0; i < count; ++i) {
        cached.add({.key = keys[first + i],
                    .seed = t.seed,
                    .output_ids = results[i].output_ids,
                    .finish_reason = finish_reason_name(results[i].finish_reason)});
        query_tokens += static_cast<std::int64_t>(results[i].output_ids.size());
      }
    }
    tokens += query_tokens;
    done += keys.size();
    log << "[" << done << "/" << left << "] query " << t.query_id << ": " << keys.size()
        << " exit answers, " << query_tokens << " tokens" << std::endl;
  }
  cached.commit();
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::ostringstream speed;  // Formatted here, so that `log` keeps its own settings.
  speed << std::fixed << std::setprecision(1) << seconds << " s, "
        << static_cast<double>(tokens) / seconds;
  log << "generated " << left << " exit answers, " << tokens << " tokens, in " << speed.str()
      << " tokens/s" << std::endl;
}

}  // namespace nanoinfer::runtime
