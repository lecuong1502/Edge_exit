// Greedy decoding on a tiny random model (label "gpu").
#include "nanoinfer/runtime/greedy.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "nanoinfer/model/device_weights.h"
#include "support/fake_qwen2.h"

namespace {

using nanoinfer::model::load_qwen2;
using nanoinfer::model::Qwen2;
using nanoinfer::runtime::FinishReason;
using nanoinfer::runtime::Generation;
using nanoinfer::runtime::greedy_decode;
using nanoinfer::runtime::KvCache;
using nanoinfer::test_support::write_runnable_qwen2;

class Greedy : public ::testing::Test {
 protected:
  static constexpr int kCapacity = 128;

  // The token with the largest logit after `ids`, from a fresh run over the whole sequence, one
  // token at a time.
  static std::int32_t next_token(Qwen2& m, const std::vector<std::int32_t>& ids) {
    KvCache cache(m.config(), {.capacity = kCapacity});
    for (std::size_t i = 0; i < ids.size(); ++i) {
      m.forward(cache, cache.main(0), std::span(ids).subspan(i, 1), static_cast<int>(i));
    }
    std::vector<float> z(m.config().vocab_size);
    EXPECT_EQ(
        cudaMemcpy(z.data(), m.logits(0, 1), z.size() * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess);
    return static_cast<std::int32_t>(std::max_element(z.begin(), z.end()) - z.begin());
  }

  // Greedy decoding of main sequence 0 of a fresh cache of kCapacity tokens.
  static Generation greedy(Qwen2& m, std::span<const std::int32_t> prompt,
                           std::span<const std::int32_t> eos, std::int64_t max_new_tokens) {
    KvCache cache(m.config(), {.capacity = kCapacity});
    return greedy_decode(m, cache, cache.main(0), prompt, eos, max_new_tokens);
  }

  Qwen2 model_{load_qwen2(write_runnable_qwen2("greedy")), kCapacity};
  // Longer than one prefill call takes, and not a multiple of it.
  const std::vector<std::int32_t> prompt_ = [] {
    std::vector<std::int32_t> p;
    for (int i = 0; i < 37; ++i) p.push_back(i * 13 % 100);
    return p;
  }();
};

TEST_F(Greedy, EachTokenIsTheMostLikelyOneGivenAllBeforeIt) {
  const Generation g = greedy(model_, prompt_, {}, 12);
  ASSERT_EQ(g.output_ids.size(), 12u);
  EXPECT_EQ(g.finish_reason, FinishReason::kMaxTokens);
  std::vector<std::int32_t> ids = prompt_;
  for (const std::int32_t id : g.output_ids) {
    ASSERT_EQ(id, next_token(model_, ids)) << "after " << ids.size() << " tokens";
    ids.push_back(id);
  }
}

// A tied model must run like one whose LM head is a copy of its embeddings.
TEST_F(Greedy, ATiedModelUsesItsEmbeddingsAsTheLmHead) {
  using nanoinfer::test_support::LmHead;
  Qwen2 tied(load_qwen2(write_runnable_qwen2("greedy_tied", LmHead::kTied)), kCapacity);
  Qwen2 copied(load_qwen2(write_runnable_qwen2("greedy_copied", LmHead::kCopyOfEmbeddings)),
               kCapacity);
  const auto want = greedy(copied, prompt_, {}, 12).output_ids;
  EXPECT_EQ(greedy(tied, prompt_, {}, 12).output_ids, want);
  EXPECT_NE(greedy(model_, prompt_, {}, 12).output_ids, want);
}

TEST_F(Greedy, StopsAtAnEosTokenAndKeepsIt) {
  const auto free_run = greedy(model_, prompt_, {}, 12).output_ids;
  const std::int32_t eos = free_run[5];
  const auto first = std::find(free_run.begin(), free_run.end(), eos);
  const Generation g = greedy(model_, prompt_, std::vector<std::int32_t>{98, eos}, 12);
  EXPECT_EQ(g.finish_reason, FinishReason::kEos);
  EXPECT_EQ(g.output_ids, std::vector<std::int32_t>(free_run.begin(), first + 1));
}

TEST_F(Greedy, FillsTheCapacityButRefusesMore) {
  const int room = kCapacity - static_cast<int>(prompt_.size());
  EXPECT_EQ(greedy(model_, prompt_, {}, room).output_ids.size(), std::size_t(room));
  EXPECT_THROW(greedy(model_, prompt_, {}, room + 1), std::invalid_argument);
  EXPECT_THROW(greedy(model_, prompt_, {}, 0), std::invalid_argument);
  EXPECT_THROW(greedy(model_, {}, {}, 1), std::invalid_argument);
  KvCache small(model_.config(), {.capacity = 50});  // Smaller than the model's length.
  EXPECT_THROW(greedy_decode(model_, small, small.main(0), prompt_, {}, 14), std::invalid_argument);
  EXPECT_EQ(greedy_decode(model_, small, small.main(0), prompt_, {}, 13).output_ids.size(), 13u);
}

}  // namespace
