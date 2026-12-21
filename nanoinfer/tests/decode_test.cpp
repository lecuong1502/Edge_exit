// Decoding, greedy and sampled, on a tiny random model (label "gpu").
#include "nanoinfer/runtime/decode.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nanoinfer/device_array.h"
#include "nanoinfer/kernels/logit_hash.h"
#include "nanoinfer/kernels/softmax_entropy.h"
#include "nanoinfer/measure/phase_timer.h"
#include "nanoinfer/model/device_weights.h"
#include "support/fake_model.h"

namespace {

using nanoinfer::model::CausalLm;
using nanoinfer::model::load_model;
using nanoinfer::runtime::decode;
using nanoinfer::runtime::decode_batch;
using nanoinfer::runtime::DecodeOptions;
using nanoinfer::runtime::FinishReason;
using nanoinfer::runtime::Generation;
using nanoinfer::runtime::KvCache;
using nanoinfer::runtime::Slot;
using nanoinfer::test_support::write_runnable_qwen2;

class Decode : public ::testing::Test {
 protected:
  static constexpr int kCapacity = 128;

  // The token with the largest logit after `ids`, from a fresh run over the whole sequence, one
  // token at a time.
  static std::int32_t next_token(CausalLm& m, const std::vector<std::int32_t>& ids) {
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
  static Generation greedy(CausalLm& m, std::span<const std::int32_t> prompt,
                           std::span<const std::int32_t> eos, std::int64_t max_new_tokens,
                           const DecodeOptions& options = {}) {
    KvCache cache(m.config(), {.capacity = kCapacity});
    return decode(m, cache, cache.main(0), prompt, eos, max_new_tokens, options);
  }

  // The logits after `ids` from a fresh run over the whole sequence, one token at a time.
  static std::vector<float> fresh_logits(CausalLm& m, const std::vector<std::int32_t>& ids) {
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

  CausalLm model_{load_model(write_runnable_qwen2("greedy")), kCapacity};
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
  CausalLm tied(load_model(write_runnable_qwen2("greedy_tied", LmHead::kTied)), kCapacity);
  CausalLm copied(load_model(write_runnable_qwen2("greedy_copied", LmHead::kCopyOfEmbeddings)),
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

// T3 at the runtime level (issue #11): in a static batch, each slot gets the tokens, logprobs, and
// logit hashes it gets alone, whatever its neighbours, their prompt lengths, settings, and when
// they finish.
class DecodeBatch : public Decode {
 protected:
  // Slot i's prompt: a different length and different tokens per slot.
  static std::vector<std::int32_t> prompt(int i) {
    std::vector<std::int32_t> p;
    for (int t = 0; t < 5 + 11 * i; ++t) p.push_back((t * 7 + i * 31) % 100);
    return p;
  }
  static std::vector<DecodeOptions> settings() {
    return {{},  // Greedy.
            {.sampling = {0.9f, 0.95f, 20}, .seed = 11, .query_id = 0},
            {.sampling = {1.3f, 1.0f, 0}, .seed = 11, .query_id = 1},
            {.sampling = {0.6f, 0.5f, 3}, .seed = 0xFFFFFFFFFFFFFFFFull, .query_id = 7}};
  }
  // Runs the slots of `which` as one static batch on main sequences 0, 1, ... of a fresh cache.
  std::vector<Generation> batch(const std::vector<int>& which, std::span<const std::int32_t> eos,
                                std::int64_t max_new_tokens) {
    KvCache cache(model_.config(), {.sequences = 4, .capacity = kCapacity});
    std::vector<std::vector<std::int32_t>> prompts;
    for (const int i : which) prompts.push_back(prompt(i));
    std::vector<Slot> slots;
    for (std::size_t k = 0; k < which.size(); ++k) {
      slots.push_back({cache.main(static_cast<int>(k)), prompts[k], settings()[which[k]]});
    }
    return decode_batch(model_, cache, slots, eos, max_new_tokens, /*logit_hashes=*/true);
  }
  Generation alone(int i, std::span<const std::int32_t> eos, std::int64_t max_new_tokens) {
    return batch({i}, eos, max_new_tokens)[0];
  }
  static void expect_same(const Generation& got, const Generation& want, const std::string& what) {
    EXPECT_EQ(got.output_ids, want.output_ids) << what;
    EXPECT_EQ(got.sampled_logprobs, want.sampled_logprobs) << what;
    EXPECT_EQ(got.logit_hashes, want.logit_hashes) << what;
    EXPECT_EQ(got.finish_reason, want.finish_reason) << what;
  }
};

TEST_F(DecodeBatch, EachSlotGetsWhatItGetsAloneWhateverTheBatch) {
  // Slot 1's sixth token ends it early; the others may meet it too.
  const std::vector<std::int32_t> eos = {alone(1, {}, 6).output_ids[5]};
  std::vector<Generation> want;
  for (int i = 0; i < 4; ++i) want.push_back(alone(i, eos, 30));
  EXPECT_EQ(want[1].finish_reason, FinishReason::kEos);
  EXPECT_EQ(want[1].output_ids.size(), 6u);
  for (const std::vector<int>& which : {std::vector<int>{0, 1, 2, 3}, std::vector<int>{3, 2, 1, 0},
                                        std::vector<int>{2, 0, 3}, std::vector<int>{1, 3}}) {
    const std::vector<Generation> got = batch(which, eos, 30);
    for (std::size_t k = 0; k < which.size(); ++k) {
      expect_same(got[k], want[which[k]],
                  "slot " + std::to_string(which[k]) + " at " + std::to_string(k) + " of " +
                      std::to_string(which.size()));
    }
  }
}

// decode() is a batch of one slot, so batch 1 and batch N share every line of the decode loop.
TEST_F(DecodeBatch, ASlotAloneIsDecode) {
  const auto p = prompt(2);
  KvCache cache(model_.config(), {.capacity = kCapacity});
  const Generation g = decode(model_, cache, cache.main(0), p, {}, 20, settings()[3]);
  const Generation want = alone(3, {}, 20);  // Slot 3: its own prompt.
  KvCache other(model_.config(), {.sequences = 2, .capacity = kCapacity});
  const std::vector<Slot> slot = {{other.main(1), p, settings()[3]}};
  const Generation batched = decode_batch(model_, other, slot, {}, 20, true)[0];
  EXPECT_EQ(g.output_ids, batched.output_ids);
  EXPECT_EQ(g.sampled_logprobs, batched.sampled_logprobs);
  EXPECT_NE(g.output_ids, want.output_ids);  // The prompt matters.
  EXPECT_TRUE(g.logit_hashes.empty());       // Only when asked.
  EXPECT_EQ(batched.logit_hashes.size(), batched.output_ids.size());
}

TEST_F(DecodeBatch, EachHashIsTheHashOfTheLogitsItsTokenCameFrom) {
  const Generation g = alone(1, {}, 6);
  ASSERT_EQ(g.logit_hashes.size(), 6u);
  std::vector<std::int32_t> ids = prompt(1);
  for (std::size_t t = 0; t < g.output_ids.size(); ++t) {
    EXPECT_EQ(g.logit_hashes[t], nanoinfer::kernels::logit_hash(fresh_logits(model_, ids))) << t;
    ids.push_back(g.output_ids[t]);
  }
}

// Online runs time each phase (issue #13): the batch starts the timer after its setup, ends the
// prefill phase once every slot has its first token, and the decode phase when it returns. Timing
// changes no bit.
TEST_F(DecodeBatch, EndsThePrefillAndDecodePhasesOfATimerAndChangesNoBit) {
  using nanoinfer::measure::Phase;
  const std::vector<int> which = {1, 2};
  const std::vector<Generation> want = batch(which, {}, 12);
  KvCache cache(model_.config(), {.sequences = 2, .capacity = kCapacity});
  const std::vector<std::vector<std::int32_t>> prompts = {prompt(1), prompt(2)};
  const std::vector<Slot> slots = {{cache.main(0), prompts[0], settings()[1]},
                                   {cache.main(1), prompts[1], settings()[2]}};
  nanoinfer::measure::PhaseTimer timer;
  const std::vector<Generation> got = decode_batch(model_, cache, slots, {}, 12, true, &timer);
  timer.end(Phase::kAnswer);  // Nothing after the batch: next to nothing.
  const auto t = timer.finish();
  for (std::size_t k = 0; k < which.size(); ++k) expect_same(got[k], want[k], "timed");
  EXPECT_GT(t.prefill_ms, 0.0);
  EXPECT_GT(t.decode_ms, 0.0);
  EXPECT_EQ(t.probe_ms, 0.0);
  EXPECT_LT(t.answer_ms, t.decode_ms);

  // One token per slot: no decode step, so the decode phase is all but empty.
  KvCache one(model_.config(), {.sequences = 2, .capacity = kCapacity});
  const std::vector<Slot> first = {{one.main(0), prompts[0], settings()[1]}};
  (void)decode_batch(model_, one, first, {}, 1, false, &timer);
  const auto u = timer.finish();
  EXPECT_GT(u.prefill_ms, 0.0);
  EXPECT_LT(u.decode_ms, u.prefill_ms);
}

TEST_F(DecodeBatch, RefusesSlotsItCannotRun) {
  KvCache cache(model_.config(), {.sequences = 2, .capacity = kCapacity});
  const auto p = prompt(0);
  auto run = [&](std::vector<Slot> slots, std::int64_t max_new = 4) {
    return decode_batch(model_, cache, slots, {}, max_new, false);
  };
  EXPECT_THROW(run({}), std::invalid_argument);
  EXPECT_THROW(run({{cache.main(0), p, {}}, {cache.main(0), p, {}}}), std::invalid_argument);
  EXPECT_THROW(run({{cache.main(0), p, {}}, {cache.main(1), {}, {}}}), std::invalid_argument);
  EXPECT_THROW(run({{cache.main(1), p, {}}}, kCapacity), std::invalid_argument);
  EXPECT_THROW(run(std::vector<Slot>(nanoinfer::kernels::kMaxRows + 1, {cache.main(0), p, {}})),
               std::invalid_argument);
  EXPECT_EQ(run({{cache.main(1), p, {}}, {cache.main(0), p, {}}}).size(), 2u);
}

// A slot that cannot be prefilled is refused before any slot runs.
TEST_F(DecodeBatch, RefusesABadSlotBeforeRunningAny) {
  KvCache cache(model_.config(),
                {.sequences = 2, .capacity = kCapacity, .branches = 1, .branch_capacity = 16});
  const auto p = prompt(1);
  decode_batch(model_, cache, std::vector<Slot>{{cache.main(1), p, {}}}, {}, 2, false);
  const int before = cache.length(cache.main(1));
  const auto branch = cache.fork(cache.main(1), 3);
  for (const KvCache::Sequence bad : {branch, cache.main(1)}) {  // A branch; a forked parent.
    const std::vector<Slot> slots = {{cache.main(0), p, {}}, {bad, p, {}}};
    EXPECT_THROW(decode_batch(model_, cache, slots, {}, 2, false), std::invalid_argument);
    EXPECT_EQ(cache.length(cache.main(0)), 0);  // Slot 0 was not prefilled.
  }
  EXPECT_EQ(cache.length(cache.main(1)), before);
}

}  // namespace
