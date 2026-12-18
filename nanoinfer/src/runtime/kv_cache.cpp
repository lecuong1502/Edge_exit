#include "nanoinfer/runtime/kv_cache.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace nanoinfer::runtime {

namespace {

void require(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument("KvCache: " + what);
}

// Entries of every sequence and branch, or throws.
std::size_t total_entries(const KvCacheSize& s) {
  require(s.sequences >= 1 && s.capacity >= 1, "needs at least one sequence of at least one token");
  require(s.branches >= 0 && (s.branches == 0 || s.branch_capacity >= 1),
          "side branches need at least one token each");
  const std::int64_t entries =
      std::int64_t{s.sequences} * s.capacity + std::int64_t{s.branches} * s.branch_capacity;
  require(entries <= std::numeric_limits<int>::max() &&
              s.capacity <= std::numeric_limits<int>::max() - s.branch_capacity,
          "more entries than an int can count");
  return static_cast<std::size_t>(entries);
}

std::string describe(const KvCacheSize& s) {
  std::string out = "a KV cache of " + std::to_string(s.sequences) + " x " +
                    std::to_string(s.capacity) + " tokens";
  if (s.branches > 0) {
    out += " and " + std::to_string(s.branches) + " side branches x " +
           std::to_string(s.branch_capacity) + " tokens";
  }
  return out;
}

}  // namespace

std::size_t KvCache::bytes(const model::ModelConfig& config, const KvCacheSize& size) {
  return static_cast<std::size_t>(config.num_layers) * 2 * total_entries(size) *
         static_cast<std::size_t>(config.kv_dim()) * sizeof(kernels::Bf16);
}

KvCache::KvCache(const model::ModelConfig& config, const KvCacheSize& size)
    : layers_(static_cast<int>(config.num_layers)),
      width_(static_cast<int>(config.kv_dim())),
      size_(size),
      entries_(total_entries(size)) {
  const std::size_t n = bytes(config, size);
  require_free_memory(n, describe(size));
  data_ = DeviceArray<kernels::Bf16>(n / sizeof(kernels::Bf16));
  states_.resize(static_cast<std::size_t>(size.sequences) + size.branches);
  for (int i = 0; i < size.sequences; ++i) {
    states_[i].layout = {.own_first = i * size.capacity, .own_capacity = size.capacity};
    states_[i].live = true;
  }
}

KvCache::State& KvCache::state(Sequence s) {
  return const_cast<State&>(static_cast<const KvCache*>(this)->state(s));
}

const KvCache::State& KvCache::state(Sequence s) const {
  require(s.index >= 0 && s.index < static_cast<int>(states_.size()) && states_[s.index].live &&
              states_[s.index].generation == s.generation,
          "the sequence is not live: discarded, or never forked");
  return states_[s.index];
}

KvCache::Sequence KvCache::main(int i) const {
  require(i >= 0 && i < size_.sequences, "there is no main sequence " + std::to_string(i));
  return {.index = i, .generation = 0};
}

KvCache::Sequence KvCache::fork(Sequence parent, int fork_position) {
  require(size_.branches > 0, "the cache has no side branches");
  const State& p = state(parent);
  require(parent.index < size_.sequences, "a side branch forks only from a main sequence");
  require(fork_position >= 0 && fork_position < p.length,
          "cannot fork after position " + std::to_string(fork_position) + " of a sequence of " +
              std::to_string(p.length) + " tokens");
  for (int i = size_.sequences; i < static_cast<int>(states_.size()); ++i) {
    State& b = states_[i];
    if (b.live) continue;
    const int branch = i - size_.sequences;
    b.layout = {.shared_first = p.layout.own_first,
                .shared = fork_position + 1,
                .own_first = size_.sequences * size_.capacity + branch * size_.branch_capacity,
                .own_capacity = size_.branch_capacity};
    b.length = fork_position + 1;
    b.parent = parent.index;
    b.live = true;
    return {.index = i, .generation = b.generation};
  }
  throw std::runtime_error("KvCache: all " + std::to_string(size_.branches) +
                           " side branches are live; discard one first");
}

void KvCache::discard(Sequence branch) {
  State& b = state(branch);
  require(branch.index >= size_.sequences, "only a side branch can be discarded");
  b.live = false;
  b.parent = -1;
  ++b.generation;
}

kernels::KvSequence KvCache::check_write(Sequence s, int first_position, int tokens) const {
  const State& w = state(s);
  const auto first = std::int64_t{first_position};
  require(tokens >= 1, "a write needs at least one token");
  require(first >= w.layout.shared && first <= w.length,
          "position " + std::to_string(first) + " cannot be written to a sequence that holds " +
              std::to_string(w.length) + " tokens, of which " + std::to_string(w.layout.shared) +
              " are shared with its parent");
  require(first + tokens <= std::int64_t{w.layout.shared} + w.layout.own_capacity,
          "positions " + std::to_string(first) + " to " + std::to_string(first + tokens - 1) +
              " are past the sequence's " +
              std::to_string(w.layout.shared + w.layout.own_capacity) + " tokens");
  for (const State& b : states_) {
    if (b.live && b.parent == s.index) {
      require(first >= b.layout.shared, "position " + std::to_string(first) +
                                            " is in the prefix of a live side branch forked after "
                                            "position " +
                                            std::to_string(b.layout.shared - 1));
    }
  }
  return w.layout;
}

void KvCache::write(Sequence s, int first_position, int tokens) {
  check_write(s, first_position, tokens);
  state(s).length = first_position + tokens;
}

int KvCache::length(Sequence s) const { return state(s).length; }

int KvCache::capacity(Sequence s) const {
  const State& w = state(s);
  return w.layout.shared + w.layout.own_capacity;
}

kernels::Bf16* KvCache::keys(std::size_t layer) {
  require(layer < static_cast<std::size_t>(layers_), "no such layer");
  return data_.get() + 2 * layer * entries_ * width_;
}

kernels::Bf16* KvCache::values(std::size_t layer) { return keys(layer) + entries_ * width_; }

}  // namespace nanoinfer::runtime
