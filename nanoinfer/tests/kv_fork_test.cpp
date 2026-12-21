// The acceptance tests of KV fork (issue #9, docs/SPEC.md §4.3) on a tiny random model (label
// "gpu"): a side branch leaves the main sequence's logits bitwise unchanged, and gives the bits
// that its tokens give in the main sequence itself.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/kv_cache.h"
#include "support/fake_model.h"

namespace {

using nanoinfer::kernels::kMaxRows;
using nanoinfer::model::CausalLm;
using nanoinfer::model::load_model;
using nanoinfer::runtime::KvCache;
using nanoinfer::runtime::KvCacheSize;
using nanoinfer::test_support::write_runnable_qwen2;

using Logits = std::vector<float>;

class KvFork : public ::testing::Test {
 protected:
  static constexpr int kCapacity = 200, kBranchCapacity = 40;

  // Runs `ids` on `s` from `first`, at most `step` tokens per call, and returns every row's logits.
  std::vector<Logits> run(KvCache& cache, KvCache::Sequence s, const std::vector<std::int32_t>& ids,
                          int first, int step = kMaxRows) {
    std::vector<Logits> out;
    const int n = static_cast<int>(ids.size()),
              vocab = static_cast<int>(model_.config().vocab_size);
    for (int i = 0; i < n; i += step) {
      const int rows = std::min(step, n - i);
      model_.forward(cache, s, std::span(ids).subspan(i, rows), first + i);
      const float* z = model_.logits(0, rows);
      for (int r = 0; r < rows; ++r) {
        Logits row(vocab);
        EXPECT_EQ(cudaMemcpy(row.data(), z + std::size_t(r) * vocab, vocab * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        out.push_back(std::move(row));
      }
    }
    return out;
  }

  static std::int32_t most_likely(const Logits& z) {
    return static_cast<std::int32_t>(std::max_element(z.begin(), z.end()) - z.begin());
  }

  static std::vector<std::int32_t> tokens(int n, int seed) {
    std::vector<std::int32_t> out;
    for (int i = 0; i < n; ++i) out.push_back((i * 37 + seed * 11) % 100);
    return out;
  }

  std::map<int, Logits> last_;  // The last logits of each branch, by cache index.
  CausalLm model_{load_model(write_runnable_qwen2("kv_fork")), kCapacity + kBranchCapacity};
  // Not a multiple of 64 (attention's chunk) or 16 (rows per call).
  const std::vector<std::int32_t> prompt_ = tokens(99, 1);
};

// Decodes the main sequence greedily, 30 tokens after the prompt. In the second run, side branches
// fork during decoding, some well before the main sequence's last token, so that a branch writing
// into the main sequence's rows would change tokens the main sequence has already stored. One
// branch is discarded at once; one stays live and decodes again after the main sequence has gone
// on. Each branch's logits must also equal those of the same tokens in one piece.
TEST_F(KvFork, SideBranchesLeaveTheMainSequenceBitwiseUnchanged) {
  struct Branch {
    KvCache::Sequence handle;
    std::vector<std::int32_t> ids;  // The main sequence's tokens up to the fork, then its own.
  };
  // Runs `n` greedy tokens on `b` after a 5-token suffix (on its first call), and checks every
  // row against the same tokens run in one piece on a fresh cache.
  auto decode_branch = [&](KvCache& cache, Branch& b, int n) {
    std::vector<Logits> z;
    if (b.ids.size() == static_cast<std::size_t>(cache.length(b.handle))) {
      const auto suffix = tokens(5, static_cast<int>(b.ids.size()));
      z = run(cache, b.handle, suffix, static_cast<int>(b.ids.size()));
      b.ids.insert(b.ids.end(), suffix.begin(), suffix.end());
    }
    for (int i = 0; i < n; ++i) {
      const std::int32_t next = most_likely(z.empty() ? last_[b.handle.index] : z.back());
      z = run(cache, b.handle, {next}, static_cast<int>(b.ids.size()));
      b.ids.push_back(next);
    }
    last_[b.handle.index] = z.back();
    KvCache fresh(model_.config(), {.capacity = kCapacity + kBranchCapacity});
    const auto want = run(fresh, fresh.main(0), b.ids, 0);
    EXPECT_EQ(std::memcmp(want.back().data(), z.back().data(), z.back().size() * sizeof(float)), 0)
        << "branch of " << b.ids.size() << " tokens";
  };
  auto decode = [&](KvCache& cache, bool with_branches) {
    const auto main = cache.main(0);
    std::vector<Logits> logits = run(cache, main, prompt_, 0);
    std::vector<std::int32_t> ids = prompt_;
    std::optional<Branch> live;
    for (int step = 0; step < 30; ++step) {
      if (with_branches && (step == 3 || step == 10 || step == 20)) {
        const int back = step == 3 ? 1 : step == 10 ? 4 : 7;  // Tokens after the fork.
        const int fork = static_cast<int>(ids.size()) - 1 - back;
        Branch b{cache.fork(main, fork), {ids.begin(), ids.begin() + fork + 1}};
        decode_branch(cache, b, 10);
        if (step == 10) {
          live = b;
        } else {
          cache.discard(b.handle);
        }
      }
      if (with_branches && live && step == 25) {
        decode_branch(cache, *live, 8);  // The main sequence is now 15 tokens past its fork.
        cache.discard(live->handle);
        live.reset();
      }
      ids.push_back(most_likely(logits.back()));
      const auto z = run(cache, main, {ids.back()}, static_cast<int>(ids.size()) - 1);
      logits.push_back(z.back());
    }
    return logits;
  };
  KvCache plain(model_.config(), {.capacity = kCapacity});
  KvCache forked(model_.config(),
                 {.capacity = kCapacity, .branches = 2, .branch_capacity = kBranchCapacity});
  const auto want = decode(plain, false), got = decode(forked, true);
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    ASSERT_EQ(std::memcmp(got[i].data(), want[i].data(), want[i].size() * sizeof(float)), 0)
        << "position " << i;
  }
}

// The branch reads the prefix where the main sequence keeps it, so it must give the bits of the
// same tokens appended to the main sequence, in any number of rows per call.
TEST_F(KvFork, ABranchGivesTheBitsOfItsTokensInTheMainSequence) {
  const auto suffix = tokens(kBranchCapacity, 2);
  std::vector<std::int32_t> whole = prompt_;
  whole.insert(whole.end(), suffix.begin(), suffix.end());
  KvCache plain(model_.config(), {.capacity = kCapacity});
  const auto all = run(plain, plain.main(0), whole, 0);
  const std::vector<Logits> want(all.begin() + std::ptrdiff_t(prompt_.size()), all.end());

  KvCache cache(model_.config(),
                {.capacity = kCapacity, .branches = 1, .branch_capacity = kBranchCapacity});
  const auto main = cache.main(0);
  run(cache, main, prompt_, 0);
  for (const int step : {1, 7, kMaxRows}) {
    SCOPED_TRACE(step);
    const auto branch = cache.fork(main, static_cast<int>(prompt_.size()) - 1);
    const auto got = run(cache, branch, suffix, static_cast<int>(prompt_.size()), step);
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
      ASSERT_EQ(std::memcmp(got[i].data(), want[i].data(), want[i].size() * sizeof(float)), 0)
          << "branch token " << i;
    }
    cache.discard(branch);
  }
}

TEST_F(KvFork, RefusesACacheForAnotherModelOrAPositionPastItsLength) {
  auto other = model_.config();
  other.num_layers += 1;
  KvCache wrong(other, {.capacity = 8});
  EXPECT_THROW(model_.forward(wrong, wrong.main(0), std::span(prompt_).subspan(0, 1), 0),
               std::invalid_argument);
  KvCache big(model_.config(), {.capacity = kCapacity + kBranchCapacity + 1});
  const std::vector<std::int32_t> one = {1};
  for (int p = 0; p < kCapacity + kBranchCapacity; p += kMaxRows) {
    const int rows = std::min(kMaxRows, kCapacity + kBranchCapacity - p);
    model_.forward(big, big.main(0), std::span(prompt_).subspan(0, rows), p);
  }
  EXPECT_THROW(model_.forward(big, big.main(0), one, kCapacity + kBranchCapacity),
               std::invalid_argument);
}

}  // namespace
