// T2 (docs/SPEC.md §9): the graph on the real weights of every main-matrix model, at every
// precision, against the golden model cases of that model and precision; plus prefill/decode
// identity and T3 (label "gpu"). Skips without the golden set or the weights.
#include "nanoinfer/model/causal_lm.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

#include "kernels/support.h"
#include "nanoinfer/kernels/philox.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/decode.h"
#include "support/real_model.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::model::CausalLm;
using nanoinfer::runtime::KvCache;
using nanoinfer::runtime::KvCacheSize;

class ModelGolden : public GoldenKernel, public ::testing::WithParamInterface<ModelCase> {
 protected:
  void SetUp() override {
    const auto& [model, precision] = GetParam();
    open_golden(*model, precision);
    if (IsSkipped()) return;
    const auto dir = std::string(precision) == "bf16" ? real_model_dir(index())
                                                      : quantized_model_dir(*model, index());
    if (!dir) GTEST_SKIP() << "no " << precision << " weights; see support/real_model.h";
    model_.emplace(nanoinfer::model::load_model(*dir), /*max_length=*/320);
    cache_.emplace(
        model_->config(),
        KvCacheSize{.sequences = 4, .capacity = 256, .branches = 1, .branch_capacity = 64});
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

  std::optional<CausalLm> model_;
  std::optional<KvCache> cache_;

 private:
  template <typename T>
  static void append(std::vector<T>& host, const T* device, std::size_t n) {
    host.resize(host.size() + n);
    cuda_ok(
        cudaMemcpy(host.data() + host.size() - n, device, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

TEST_P(ModelGolden, T2LogitsAndHiddenStatesWithinTolerance) {
  for (const std::string name : {"model/plain", "model/chat_math", "model/chat_long"}) {
    SCOPED_TRACE(name);
    const auto ids = i32(load(name + "/ids"));
    const Output out = run(ids, kMaxRows);
    expect_close(load(name + "/hidden"), out.hidden);
    expect_close(load(name + "/logits"), out.logits);
  }
}

// SPEC §4.4: prefill in chunks gives the bits of decoding one token at a time.
TEST_P(ModelGolden, PrefillIsBitwiseIdenticalToDecode) {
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
TEST_P(ModelGolden, ASideBranchMatchesTheMainSequenceAndLeavesItUnchanged) {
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

// T3 at the model level (issue #11): one forward() over tokens of several sequences, each at its
// own position, gives every row the bits it gets alone, whatever the other rows are, in any order,
// and when a sequence leaves the batch early.
TEST_P(ModelGolden, RowsOfSeveralSequencesGiveTheBitsEachGivesAlone) {
  const auto ids = i32(load("model/chat_long/ids"));
  const std::span<const std::int32_t> all(ids);
  const std::size_t vocab = model_->config().vocab_size;
  constexpr int kSteps = 12;
  struct Lane {
    KvCache::Sequence s;
    std::span<const std::int32_t> next;  // One token per step.
    int start;                           // The position of next[0].
    int steps;                           // Lane 2 leaves the batch early.
    std::vector<float> alone;            // [steps, vocab]
  };
  std::vector<Lane> lanes;
  const int longest = std::min<int>(static_cast<int>(all.size()) - 3 * 3 - kSteps, 200);
  ASSERT_GE(longest - 9 * 3, 1);
  for (int i = 0; i < 4; ++i) {
    const int n = longest - 9 * i;  // A different prompt length per sequence.
    const auto tokens = all.subspan(3 * i, n + kSteps);
    run(cache_->main(i), tokens.first(n), kMaxRows);
    lanes.push_back({cache_->main(i), tokens.subspan(n), n, i == 2 ? kSteps / 2 : kSteps, {}});
  }
  const int fork = lanes[0].start - 1;
  lanes.push_back(
      {cache_->fork(cache_->main(0), fork), all.subspan(40, kSteps), fork + 1, kSteps, {}});
  for (Lane& lane : lanes) lane.alone = run(lane.s, lane.next, 1, lane.start).logits;

  for (int step = 0; step < kSteps; ++step) {
    std::vector<int> order;
    for (int l = 0; l < static_cast<int>(lanes.size()); ++l) {
      if (step < lanes[l].steps) order.push_back(l);
    }
    if (step % 2 == 1) std::reverse(order.begin(), order.end());
    std::vector<CausalLm::Token> tokens;
    for (const int l : order) {
      tokens.push_back({lanes[l].s, lanes[l].next[step], lanes[l].start + step});
    }
    model_->forward(*cache_, tokens);
    const float* logits = model_->logits(0, static_cast<int>(tokens.size()));
    for (std::size_t r = 0; r < order.size(); ++r) {
      std::vector<float> got(vocab);
      cuda_ok(cudaMemcpy(got.data(), logits + r * vocab, vocab * sizeof(float),
                         cudaMemcpyDeviceToHost));
      const auto& alone = lanes[order[r]].alone;
      EXPECT_TRUE(same_bits(got, std::vector<float>(alone.begin() + step * vocab,
                                                    alone.begin() + (step + 1) * vocab)))
          << "lane " << order[r] << " step " << step;
    }
  }
}

// T3 for side branches (docs/SPEC.md §9): the sampled tokens and logprobs of branches decoded four
// at a time are those of each branch decoded alone.
TEST_P(ModelGolden, SampledSideBranchesGetTheSameTokensAtBatchOneAndFour) {
  using namespace nanoinfer::runtime;
  const auto ids = i32(load("model/chat_math/ids"));
  const int n = static_cast<int>(ids.size());
  const std::vector<std::int32_t> inserted(ids.begin(), ids.begin() + 3);
  const auto decode_forks = [&](std::span<const int> forks) {
    KvCache cache(model_->config(), {.capacity = n, .branches = 4, .branch_capacity = 32});
    for (int i = 0; i < n; i += kMaxRows) {
      const int rows = std::min(kMaxRows, n - i);
      model_->forward(cache, cache.main(0), std::span(ids).subspan(i, rows), i);
    }
    std::vector<Slot> slots;
    for (const int fork : forks) {
      slots.push_back({.sequence = cache.fork(cache.main(0), fork),
                       .prompt_ids = inserted,
                       .options = {.sampling = {0.6f, 0.95f, 0},
                                   .seed = 5,
                                   .branch_id = nanoinfer::kernels::side_branch_id(2, 0, 0, fork)},
                       .first_position = fork + 1});
    }
    return decode_batch(*model_, cache, slots, {}, 20);
  };
  const std::vector<int> forks = {n - 1, 5, n / 2, n / 2 + 1};
  const auto together = decode_forks(forks);
  for (std::size_t i = 0; i < forks.size(); ++i) {
    const auto alone = decode_forks(std::span(forks).subspan(i, 1))[0];
    EXPECT_EQ(together[i].output_ids, alone.output_ids) << "fork " << forks[i];
    EXPECT_EQ(together[i].sampled_logprobs, alone.sampled_logprobs) << "fork " << forks[i];
  }
}

TEST_P(ModelGolden, RefusesTokensOfOneSequenceThatAreNotOneRunOfPositions) {
  const std::vector<std::int32_t> two = {1, 2};
  run(cache_->main(0), two, kMaxRows);
  run(cache_->main(1), two, kMaxRows);
  const auto a = cache_->main(0), b = cache_->main(1);
  using T = CausalLm::Token;
  auto forward = [&](std::vector<T> tokens) { model_->forward(*cache_, tokens); };
  EXPECT_THROW(forward({}), std::invalid_argument);
  EXPECT_THROW(forward(std::vector<T>(kMaxRows + 1, T{a, 1, 2})), std::invalid_argument);
  EXPECT_THROW(forward({T{a, 1, 2}, T{b, 1, 2}, T{a, 1, 3}}), std::invalid_argument);  // Split.
  EXPECT_THROW(forward({T{a, 1, 2}, T{a, 1, 4}}), std::invalid_argument);              // A gap.
  EXPECT_THROW(forward({T{a, 1, 3}, T{a, 1, 2}}), std::invalid_argument);              // Backwards.
  EXPECT_THROW(forward({T{a, 1, 2}, T{b, -1, 2}}), std::invalid_argument);
  forward({T{a, 1, 2}, T{a, 1, 3}, T{b, 1, 2}});
  EXPECT_EQ(cache_->length(a), 4);
  EXPECT_EQ(cache_->length(b), 3);
}

TEST_P(ModelGolden, RefusesTokensAndPositionsItCannotTake) {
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

INSTANTIATE_TEST_SUITE_P(
    MainMatrix, ModelGolden,
    ::testing::ValuesIn(main_matrix_at({"bf16", "w4-awq", "w4-gptq", "w3", "fp8"})), case_name);

}  // namespace
