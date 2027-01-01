#include "nanoinfer/runtime/side_branches.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "nanoinfer/kernels/philox.h"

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

}  // namespace nanoinfer::runtime
