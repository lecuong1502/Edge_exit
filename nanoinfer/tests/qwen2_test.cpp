// T2 (docs/SPEC.md §9): the Qwen2 graph on the real R1-Distill-Qwen-1.5B weights against the
// golden model cases, plus prefill/decode identity (label "gpu"). Skips without the golden set or
// the weights.
#include "nanoinfer/model/qwen2.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <optional>
#include <stdexcept>

#include "kernels/support.h"
#include "nanoinfer/model/device_weights.h"
#include "support/real_model.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::model::Qwen2;
using nanoinfer::runtime::KvCache;
using nanoinfer::runtime::KvCacheSize;

class Qwen2Golden : public GoldenKernel {
 protected:
  void SetUp() override {
    GoldenKernel::SetUp();
    if (IsSkipped()) return;
    const auto dir = real_model_dir(index());
    if (!dir) GTEST_SKIP() << "weights not in the HF cache; set EDGEEXIT_MODEL_DIR";
    model_.emplace(nanoinfer::model::load_qwen2(*dir), /*max_length=*/320);
    cache_.emplace(model_->config(),
                   KvCacheSize{.capacity = 256, .branches = 1, .branch_capacity = 64});
  }

  struct Output {
    std::vector<Bf16> hidden;
    std::vector<float> logits;
  };

  // Feeds `ids` to `s` from position `start`, `step` tokens per call, and collects every
  // position's output.
  Output run(KvCache::Sequence s, std::span<const std::int32_t> ids, int step, int start = 0) {
    Output out;
    const int n = static_cast<int>(ids.size());
    for (int i = 0; i < n; i += step) {
      const int rows = std::min(step, n - i);
      model_->forward(*cache_, s, ids.subspan(i, rows), start + i);
      append(out.hidden, model_->hidden(), std::size_t(rows) * model_->config().hidden_size);
      append(out.logits, model_->logits(0, rows), std::size_t(rows) * model_->config().vocab_size);
    }
    return out;
  }

  Output run(std::span<const std::int32_t> ids, int step) {
    return run(cache_->main(0), ids, step);
  }

  std::optional<Qwen2> model_;
  std::optional<KvCache> cache_;

 private:
  template <typename T>
  static void append(std::vector<T>& host, const T* device, std::size_t n) {
    host.resize(host.size() + n);
    cuda_ok(
        cudaMemcpy(host.data() + host.size() - n, device, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

TEST_F(Qwen2Golden, T2LogitsAndHiddenStatesWithinTolerance) {
  for (const std::string name : {"model/plain", "model/chat_math", "model/chat_long"}) {
    SCOPED_TRACE(name);
    const auto ids = i32(load(name + "/ids"));
    const Output out = run(ids, kMaxRows);
    expect_close(load(name + "/hidden"), out.hidden);
    expect_close(load(name + "/logits"), out.logits);
  }
}

// SPEC §4.4: prefill in chunks gives the bits of decoding one token at a time.
TEST_F(Qwen2Golden, PrefillIsBitwiseIdenticalToDecode) {
  const auto ids = i32(load("model/chat_math/ids"));
  const Output decode = run(ids, 1);
  for (const int step : {5, kMaxRows}) {
    SCOPED_TRACE(step);
    const Output prefill = run(ids, step);
    EXPECT_TRUE(same_bits(prefill.hidden, decode.hidden));
    EXPECT_TRUE(same_bits(prefill.logits, decode.logits));
  }
}

// Issue #9 on the real model: a side branch forked inside the prompt gives the bits of the same
// tokens in the main sequence, and the main sequence's next token is unchanged by it.
TEST_F(Qwen2Golden, ASideBranchMatchesTheMainSequenceAndLeavesItUnchanged) {
  const auto ids = i32(load("model/chat_math/ids"));
  const std::span<const std::int32_t> all(ids);
  const int fork = static_cast<int>(ids.size()) - 21;  // The last prefix token: 20 follow it.
  const Output whole = run(all, kMaxRows);
  const std::size_t vocab = model_->config().vocab_size;
  const std::vector<float> after(whole.logits.end() - 20 * vocab, whole.logits.end());

  const auto main = cache_->main(0);
  run(main, all.subspan(0, fork + 1), kMaxRows);
  const auto branch = cache_->fork(main, fork);
  EXPECT_TRUE(same_bits(run(branch, all.subspan(fork + 1), 3, fork + 1).logits, after));
  // The main sequence goes on while the branch lives, then after it is discarded.
  EXPECT_TRUE(same_bits(run(main, all.subspan(fork + 1, 10), 1, fork + 1).logits,
                        std::vector<float>(after.begin(), after.begin() + 10 * vocab)));
  cache_->discard(branch);
  EXPECT_TRUE(same_bits(run(main, all.subspan(fork + 11), kMaxRows, fork + 11).logits,
                        std::vector<float>(after.begin() + 10 * vocab, after.end())));
}

TEST_F(Qwen2Golden, RefusesTokensAndPositionsItCannotTake) {
  const std::vector<std::int32_t> one = {1}, many(kMaxRows + 1, 1);
  auto forward = [&](std::span<const std::int32_t> ids, int first) {
    model_->forward(*cache_, cache_->main(0), ids, first);
  };
  EXPECT_THROW(forward({}, 0), std::invalid_argument);
  EXPECT_THROW(forward(many, 0), std::invalid_argument);
  EXPECT_THROW(forward(one, -1), std::invalid_argument);
  EXPECT_THROW(forward(one, 1), std::invalid_argument);  // Position 0 was not run.
  EXPECT_THROW(forward(std::vector<std::int32_t>{-1}, 0), std::invalid_argument);
  EXPECT_THROW(forward(std::vector<std::int32_t>{151936}, 0), std::invalid_argument);
  forward(one, 0);
  EXPECT_THROW((void)model_->logits(0, 2), std::invalid_argument);  // Only one row was run.
}

}  // namespace
