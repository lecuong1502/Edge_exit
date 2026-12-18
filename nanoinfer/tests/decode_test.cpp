// Decoding, greedy and sampled, on a tiny random model (label "gpu").
#include "nanoinfer/runtime/decode.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <utility>
#include <vector>

#include "nanoinfer/device_array.h"
#include "nanoinfer/kernels/softmax_entropy.h"
#include "nanoinfer/model/device_weights.h"
#include "support/fake_qwen2.h"

namespace {

using nanoinfer::model::load_qwen2;
using nanoinfer::model::Qwen2;
using nanoinfer::runtime::decode;
using nanoinfer::runtime::DecodeOptions;
using nanoinfer::runtime::FinishReason;
using nanoinfer::runtime::Generation;
using nanoinfer::runtime::KvCache;
using nanoinfer::test_support::write_runnable_qwen2;

class Decode : public ::testing::Test {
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
                           std::span<const std::int32_t> eos, std::int64_t max_new_tokens,
                           const DecodeOptions& options = {}) {
    KvCache cache(m.config(), {.capacity = kCapacity});
    return decode(m, cache, cache.main(0), prompt, eos, max_new_tokens, options);
  }

  // The logits after `ids` from a fresh run over the whole sequence, one token at a time.
  static std::vector<float> fresh_logits(Qwen2& m, const std::vector<std::int32_t>& ids) {
    KvCache cache(m.config(), {.capacity = kCapacity});
    for (std::size_t i = 0; i < ids.size(); ++i) {
      m.forward(cache, cache.main(0), std::span(ids).subspan(i, 1), static_cast<int>(i));
    }
    std::vector<float> z(m.config().vocab_size);
    EXPECT_EQ(
        cudaMemcpy(z.data(), m.logits(0, 1), z.size() * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess);
    return z;
  }

  // What the sampler draws from `z` at `position`, and the token's logprob.
  static std::pair<std::int32_t, float> draw(const std::vector<float>& z, const DecodeOptions& o,
                                             int position) {
    using namespace nanoinfer::kernels;
    const int vocab = static_cast<int>(z.size());
    nanoinfer::DeviceArray<float> dz(z.size()), lse(1), entropy(1), lp(1),
        scratch(sample_scratch_size(vocab, 1));
    nanoinfer::DeviceArray<double> lse_scratch(softmax_entropy_scratch_size(vocab, 1));
    nanoinfer::DeviceArray<SamplingParams> p(1);
    nanoinfer::DeviceArray<SamplerKey> k(1);
    nanoinfer::DeviceArray<std::int32_t> id(1);
    const SamplerKey key{.seed = o.seed,
                         .query_id = o.query_id,
                         .position = static_cast<std::uint32_t>(position),
                         .branch_id = o.branch_id};
    EXPECT_EQ(cudaMemcpy(dz.get(), z.data(), dz.bytes(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(p.get(), &o.sampling, p.bytes(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(k.get(), &key, k.bytes(), cudaMemcpyHostToDevice), cudaSuccess);
    softmax_entropy(dz.get(), vocab, 1, lse_scratch.get(), lse.get(), entropy.get(), nullptr);
    sample(dz.get(), vocab, 1, p.get(), k.get(), lse.get(), scratch.get(),
           {.ids = id.get(), .logprobs = lp.get()}, nullptr);
    std::pair<std::int32_t, float> out;
    EXPECT_EQ(cudaMemcpy(&out.first, id.get(), 4, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(&out.second, lp.get(), 4, cudaMemcpyDeviceToHost), cudaSuccess);
    return out;
  }

  const DecodeOptions sampled_{.sampling = {0.9f, 0.95f, 20}, .seed = 11, .query_id = 4};

  Qwen2 model_{load_qwen2(write_runnable_qwen2("greedy")), kCapacity};
  // Longer than one prefill call takes, and not a multiple of it.
  const std::vector<std::int32_t> prompt_ = [] {
    std::vector<std::int32_t> p;
    for (int i = 0; i < 37; ++i) p.push_back(i * 13 % 100);
    return p;
  }();
};

TEST_F(Decode, EachTokenIsTheMostLikelyOneGivenAllBeforeIt) {
  const Generation g = greedy(model_, prompt_, {}, 12);
  ASSERT_EQ(g.output_ids.size(), 12u);
  EXPECT_EQ(g.finish_reason, FinishReason::kMaxTokens);
  std::vector<std::int32_t> ids = prompt_;
  for (const std::int32_t id : g.output_ids) {
    ASSERT_EQ(id, next_token(model_, ids)) << "after " << ids.size() << " tokens";
    ids.push_back(id);
  }
}

// Sampling: each token is the sampler's draw from the logits of a fresh run over everything before
// it, keyed by its own position; each logprob is that token's, under the model's distribution.
TEST_F(Decode, EachSampledTokenIsTheDrawGivenAllBeforeIt) {
  const Generation g = greedy(model_, prompt_, {}, 12, sampled_);
  ASSERT_EQ(g.output_ids.size(), 12u);
  ASSERT_EQ(g.sampled_logprobs.size(), 12u);
  std::vector<std::int32_t> ids = prompt_;
  for (std::size_t i = 0; i < g.output_ids.size(); ++i) {
    const auto [id, logprob] =
        draw(fresh_logits(model_, ids), sampled_, static_cast<int>(ids.size()));
    ASSERT_EQ(g.output_ids[i], id) << "token " << i;
    EXPECT_EQ(std::bit_cast<std::uint32_t>(g.sampled_logprobs[i]),
              std::bit_cast<std::uint32_t>(logprob))
        << "token " << i;
    ids.push_back(id);
  }
  EXPECT_NE(g.output_ids, greedy(model_, prompt_, {}, 12).output_ids);  // It does sample.
}

TEST_F(Decode, TheSameKeyGivesTheSameTokensAndAnotherKeyOthers) {
  const Generation a = greedy(model_, prompt_, {}, 20, sampled_);
  const Generation b = greedy(model_, prompt_, {}, 20, sampled_);
  EXPECT_EQ(a.output_ids, b.output_ids);
  EXPECT_EQ(a.sampled_logprobs, b.sampled_logprobs);
  DecodeOptions seed = sampled_;
  seed.seed = 12;
  EXPECT_NE(greedy(model_, prompt_, {}, 20, seed).output_ids, a.output_ids);
  DecodeOptions query = sampled_;
  query.query_id = 5;
  EXPECT_NE(greedy(model_, prompt_, {}, 20, query).output_ids, a.output_ids);
  DecodeOptions branch = sampled_;
  branch.branch_id = nanoinfer::kernels::side_branch_id(2, 0, 0, 36);
  EXPECT_NE(greedy(model_, prompt_, {}, 20, branch).output_ids, a.output_ids);
}

TEST_F(Decode, GreedyLogprobsAreTheChosenTokensUnderTheModel) {
  const Generation g = greedy(model_, prompt_, {}, 5);
  std::vector<std::int32_t> ids = prompt_;
  for (std::size_t i = 0; i < g.output_ids.size(); ++i) {
    EXPECT_EQ(draw(fresh_logits(model_, ids), {}, static_cast<int>(ids.size())).second,
              g.sampled_logprobs[i]);
    ids.push_back(g.output_ids[i]);
  }
}

// A tied model must run like one whose LM head is a copy of its embeddings.
TEST_F(Decode, ATiedModelUsesItsEmbeddingsAsTheLmHead) {
  using nanoinfer::test_support::LmHead;
  Qwen2 tied(load_qwen2(write_runnable_qwen2("greedy_tied", LmHead::kTied)), kCapacity);
  Qwen2 copied(load_qwen2(write_runnable_qwen2("greedy_copied", LmHead::kCopyOfEmbeddings)),
               kCapacity);
  const auto want = greedy(copied, prompt_, {}, 12).output_ids;
  EXPECT_EQ(greedy(tied, prompt_, {}, 12).output_ids, want);
  EXPECT_NE(greedy(model_, prompt_, {}, 12).output_ids, want);
}

TEST_F(Decode, StopsAtAnEosTokenAndKeepsIt) {
  const auto free_run = greedy(model_, prompt_, {}, 12).output_ids;
  const std::int32_t eos = free_run[5];
  const auto first = std::find(free_run.begin(), free_run.end(), eos);
  const Generation g = greedy(model_, prompt_, std::vector<std::int32_t>{98, eos}, 12);
  EXPECT_EQ(g.finish_reason, FinishReason::kEos);
  EXPECT_EQ(g.output_ids, std::vector<std::int32_t>(free_run.begin(), first + 1));
}

TEST_F(Decode, FillsTheCapacityButRefusesMore) {
  const int room = kCapacity - static_cast<int>(prompt_.size());
  EXPECT_EQ(greedy(model_, prompt_, {}, room).output_ids.size(), std::size_t(room));
  EXPECT_THROW(greedy(model_, prompt_, {}, room + 1), std::invalid_argument);
  EXPECT_THROW(greedy(model_, prompt_, {}, 0), std::invalid_argument);
  EXPECT_THROW(greedy(model_, {}, {}, 1), std::invalid_argument);
  KvCache small(model_.config(), {.capacity = 50});  // Smaller than the model's length.
  EXPECT_THROW(decode(model_, small, small.main(0), prompt_, {}, 14), std::invalid_argument);
  EXPECT_EQ(decode(model_, small, small.main(0), prompt_, {}, 13).output_ids.size(), 13u);
}

}  // namespace
