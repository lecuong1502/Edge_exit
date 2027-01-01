#include "nanoinfer/runtime/side_branches.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "nanoinfer/device_array.h"
#include "nanoinfer/kernels/philox.h"
#include "nanoinfer/kernels/softmax_entropy.h"

namespace nanoinfer::runtime {

namespace {

const std::vector<std::int32_t>& inserted_string(const io::RunSpec& spec, io::BranchKind kind,
                                                 std::uint32_t variant) {
  const auto& strings = inserted_strings(spec, kind);
  if (variant >= strings.size()) {
    throw std::invalid_argument("the run spec has no variant " + std::to_string(variant) +
                                " of the string this side branch inserts");
  }
  return strings[variant];
}

// The live branches of one batch, discarded when it ends, however it ends.
class LiveBranches {
 public:
  explicit LiveBranches(KvCache& cache) : cache_(cache) {}
  ~LiveBranches() {
    for (const KvCache::Sequence s : live_) cache_.discard(s);
  }
  LiveBranches(const LiveBranches&) = delete;
  LiveBranches& operator=(const LiveBranches&) = delete;

  KvCache::Sequence fork(KvCache::Sequence main, int position) {
    live_.push_back(cache_.fork(main, position));
    return live_.back();
  }

 private:
  KvCache& cache_;
  std::vector<KvCache::Sequence> live_;
};

}  // namespace

const std::vector<std::vector<std::int32_t>>& inserted_strings(const io::RunSpec& spec,
                                                               io::BranchKind kind) {
  const bool exits = kind == io::BranchKind::kExitAnswer || kind == io::BranchKind::kLabelAnswer;
  return exits ? spec.exit_suffixes : spec.probe_prompts;
}

std::int64_t branch_tokens(const io::RunSpec& spec, io::BranchKind kind, std::uint32_t variant) {
  return static_cast<std::int64_t>(inserted_string(spec, kind, variant).size()) +
         spec.side_branches.at(kind).sampling.max_new_tokens;
}

void require_branch_seed(const io::RunSpec& spec, io::BranchKind kind,
                         std::optional<std::uint64_t> seed) {
  if (spec.side_branches.at(kind).sampling.temperature != 0.0 && !seed) {
    throw std::runtime_error("side branches of this kind are sampled, but the traces have no seed");
  }
}

std::vector<Generation> decode_side_branches(model::CausalLm& model, KvCache& cache,
                                             const MainSequence& main, const io::RunSpec& spec,
                                             io::BranchKind kind, std::span<const Fork> forks,
                                             int batch, const StopCondition& stop) {
  if (batch < 1) throw std::invalid_argument("a batch has at least one side branch");
  const io::SideBranch& settings = spec.side_branches.at(kind);
  require_branch_seed(spec, kind, main.seed);
  std::vector<Generation> out;
  for (std::size_t first = 0; first < forks.size(); first += static_cast<std::size_t>(batch)) {
    const auto count = std::min(static_cast<std::size_t>(batch), forks.size() - first);
    LiveBranches live(cache);
    std::vector<Slot> slots;
    for (const Fork& f : forks.subspan(first, count)) {
      const auto last = static_cast<int>(main.prompt_tokens + f.position - 1);  // Of the prefix.
      slots.push_back(
          {.sequence = live.fork(main.sequence, last),
           .prompt_ids = inserted_string(spec, kind, f.variant),
           .options = {.sampling = sampling_params(settings.sampling),
                       .seed = main.seed.value_or(0),
                       .query_id = main.query_id,
                       .branch_id = kernels::side_branch_id(settings.code, f.variant, /*replica=*/0,
                                                            static_cast<std::uint32_t>(last))},
           .first_position = last + 1,
           .stop = stop});
    }
    for (Generation& g :
         decode_batch(model, cache, slots, spec.eos_ids, settings.sampling.max_new_tokens)) {
      out.push_back(std::move(g));
    }
  }
  return out;
}

std::vector<float> side_branch_entropies(model::CausalLm& model, KvCache& cache,
                                         const MainSequence& main,
                                         std::span<const std::vector<std::int32_t>> strings,
                                         std::span<const Fork> forks, float temperature) {
  const int vocab = static_cast<int>(model.config().vocab_size);
  DeviceArray<double> scratch(kernels::softmax_entropy_scratch_size(vocab, 1));
  DeviceArray<float> logsumexp(1), entropy(1);
  std::vector<float> out;
  for (const Fork& f : forks) {
    if (f.variant >= strings.size() || strings[f.variant].empty()) {
      throw std::invalid_argument("there is no string " + std::to_string(f.variant) +
                                  " to insert on a side branch");
    }
    const std::span<const std::int32_t> ids = strings[f.variant];
    const auto last = static_cast<int>(main.prompt_tokens + f.position - 1);  // Of the prefix.
    LiveBranches live(cache);
    const KvCache::Sequence branch = live.fork(main.sequence, last);
    int rows = 0;
    for (std::size_t first = 0; first < ids.size(); first += kernels::kMaxRows) {
      const auto part =
          ids.subspan(first, std::min<std::size_t>(kernels::kMaxRows, ids.size() - first));
      model.forward(cache, branch, part, last + 1 + static_cast<int>(first));
      rows = static_cast<int>(part.size());
    }
    kernels::softmax_entropy(model.logits(rows - 1, 1), vocab, 1, scratch.get(), logsumexp.get(),
                             entropy.get(), nullptr, temperature);
    float& value = out.emplace_back();
    check_cuda(cudaMemcpy(&value, entropy.get(), sizeof(float), cudaMemcpyDeviceToHost),
               "reading the entropy of a side branch");
    if (!std::isfinite(value)) {
      throw std::runtime_error("the logits of query " + std::to_string(main.query_id) +
                               " after a probe at position " + std::to_string(f.position) +
                               " contain a NaN or +inf, or no finite value");
    }
  }
  return out;
}

}  // namespace nanoinfer::runtime
