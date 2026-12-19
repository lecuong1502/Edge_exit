#include "nanoinfer/kernels/sample.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

#include "kernels/support.h"
#include "nanoinfer/kernels/argmax.h"
#include "nanoinfer/kernels/softmax_entropy.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::philox_words;
using nanoinfer::kernels::sample;
using nanoinfer::kernels::sample_scratch_size;
using nanoinfer::kernels::SampleOutputs;
using nanoinfer::kernels::SamplerKey;
using nanoinfer::kernels::SamplingParams;

struct Result {
  std::vector<std::int32_t> ids, kept;
  std::vector<float> logprobs;
};

Result run(const std::vector<float>& logits, int vocab, const std::vector<SamplingParams>& params,
           const std::vector<SamplerKey>& keys) {
  const int rows = static_cast<int>(params.size());
  const DeviceBuffer<float> z(logits);
  const DeviceBuffer<SamplingParams> p(params);
  const DeviceBuffer<SamplerKey> k(keys);
  DeviceBuffer<double> lse_scratch(nanoinfer::kernels::softmax_entropy_scratch_size(vocab, rows));
  DeviceBuffer<float> lse(rows), entropy(rows), scratch(sample_scratch_size(vocab, rows)),
      logprobs(rows);
  DeviceBuffer<std::int32_t> ids(rows), kept(rows);
  nanoinfer::kernels::softmax_entropy(z.get(), vocab, rows, lse_scratch.get(), lse.get(),
                                      entropy.get(), nullptr);
  sample(z.get(), vocab, rows, p.get(), k.get(), lse.get(), scratch.get(),
         SampleOutputs{.ids = ids.get(), .logprobs = logprobs.get(), .kept = kept.get()}, nullptr);
  return {ids.host(), kept.host(), logprobs.host()};
}

std::vector<float> random_logits(std::size_t n, unsigned seed, float scale) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<float> out(n);
  for (float& x : out) x = normal(gen);
  return out;
}

class SampleGolden : public GoldenKernel {
 protected:
  struct Case {
    std::vector<float> logits;
    int vocab = 0;
    std::vector<SamplingParams> params;
    std::vector<SamplerKey> keys;
  };
  static Case read() {
    Case c;
    const auto z = load("sample/logits");
    c.logits = z.to_float();
    c.vocab = static_cast<int>(z.shape[1]);
    const auto temp = load("sample/temperature").to_float(),
               top_p = load("sample/top_p").to_float();
    const auto top_k = load("sample/top_k").to_int64(), seed = load("sample/seed").to_int64();
    const auto query = load("sample/query_id").to_int64(),
               branch = load("sample/branch_id").to_int64();
    const auto position = load("sample/position").to_int64();
    for (std::size_t r = 0; r < temp.size(); ++r) {
      c.params.push_back({temp[r], top_p[r], static_cast<std::int32_t>(top_k[r])});
      c.keys.push_back({.seed = static_cast<std::uint64_t>(seed[r]),
                        .query_id = static_cast<std::uint32_t>(query[r]),
                        .position = static_cast<std::uint32_t>(position[r]),
                        .branch_id = static_cast<std::uint64_t>(branch[r])});
    }
    return c;
  }
};

TEST_F(SampleGolden, T1PhiloxWordsAreExact) {
  const Case c = read();
  const auto want = load("sample/philox").to_int64();
  for (std::size_t r = 0; r < c.keys.size(); ++r) {
    for (int w = 0; w < 4; ++w) {
      EXPECT_EQ(philox_words(c.keys[r]).v[w], static_cast<std::uint32_t>(want[4 * r + w]))
          << "row " << r << ", word " << w;
    }
  }
}

TEST_F(SampleGolden, T1TokensAndKeptCountsAreExact) {
  const Case c = read();
  const Result got = run(c.logits, c.vocab, c.params, c.keys);
  EXPECT_EQ(got.ids, i32(load("sample/token")));
  EXPECT_EQ(got.kept, i32(load("sample/kept")));
}

// The acceptance criterion of issue #10: a row's token does not depend on the rest of the batch.
TEST_F(SampleGolden, EachRowAloneGivesTheSameTokenAsInTheBatch) {
  const Case c = read();
  const Result all = run(c.logits, c.vocab, c.params, c.keys);
  for (std::size_t r = 0; r < c.keys.size(); ++r) {
    const Result one =
        run(slice(c.logits, r * c.vocab, c.vocab), c.vocab, {c.params[r]}, {c.keys[r]});
    EXPECT_EQ(one.ids[0], all.ids[r]) << "row " << r;
    EXPECT_EQ(one.kept[0], all.kept[r]) << "row " << r;
    EXPECT_TRUE(same_bits(one.logprobs, slice(all.logprobs, r, 1))) << "row " << r;
  }
}

// Sixteen rows with mixed settings: each row alone, and the batch in another order, give the same
// bits.
TEST(Sample, ARowsResultDoesNotDependOnTheOtherRows) {
  constexpr int kVocab = 151936, kRows = 16;
  const auto z = random_logits(std::size_t{kRows} * kVocab, 1, 3.0f);
  std::vector<SamplingParams> params;
  std::vector<SamplerKey> keys;
  for (int r = 0; r < kRows; ++r) {
    params.push_back(
        {r % 4 == 0 ? 0.0f : 0.6f + 0.1f * (r % 3), r % 2 ? 0.95f : 1.0f, r % 5 == 1 ? 20 : 0});
    keys.push_back({.seed = 9, .query_id = static_cast<std::uint32_t>(r), .position = 100});
  }
  const Result all = run(z, kVocab, params, keys);
  for (int r = 0; r < kRows; ++r) {
    const Result one =
        run(slice(z, std::size_t(r) * kVocab, kVocab), kVocab, {params[r]}, {keys[r]});
    EXPECT_EQ(one.ids[0], all.ids[r]) << r;
    EXPECT_EQ(one.kept[0], all.kept[r]) << r;
    EXPECT_TRUE(same_bits(one.logprobs, slice(all.logprobs, r, 1))) << r;
  }
}

TEST(Sample, GreedyAndTopOneAreArgmax) {
  constexpr int kVocab = 5000, kRows = 4;
  const auto z = random_logits(kRows * kVocab, 2, 2.0f);
  const DeviceBuffer<float> dz(z);
  DeviceBuffer<std::int32_t> want(kRows);
  nanoinfer::kernels::argmax(dz.get(), kVocab, kRows, want.get(), nullptr);
  const std::vector<SamplerKey> keys(kRows, SamplerKey{.seed = 3});
  for (const SamplingParams p : {SamplingParams{0.0f, 1.0f, 0}, SamplingParams{0.8f, 1.0f, 1},
                                 SamplingParams{0.8f, 1e-6f, 0}}) {
    const Result got = run(z, kVocab, std::vector(kRows, p), keys);
    EXPECT_EQ(got.ids, want.host());
    EXPECT_EQ(got.kept, std::vector<std::int32_t>(kRows, 1));
  }
}

// Greedy gives a tie to the lowest ID, like argmax(). Top-k keeps every tied token, like HF.
TEST(Sample, GreedyBreaksATieByTheLowestIdAndTopKKeepsTheTie) {
  constexpr int kVocab = 5000;
  auto z = random_logits(kVocab, 3, 2.0f);
  z[4000] = z[7] = 50.0f;
  EXPECT_EQ(run(z, kVocab, {{0.0f, 1.0f, 0}}, {{}}).ids[0], 7);
  const Result top1 = run(z, kVocab, {{1.0f, 1.0f, 1}}, {{}});
  EXPECT_EQ(top1.kept[0], 2);
  EXPECT_TRUE(top1.ids[0] == 7 || top1.ids[0] == 4000) << top1.ids[0];
}

TEST(Sample, TheLogprobIsUnderTheModelsOwnDistribution) {
  constexpr int kVocab = 3000;
  const auto z = random_logits(kVocab, 4, 2.0f);
  double total = 0;
  const double top = *std::max_element(z.begin(), z.end());
  for (const float x : z) total += std::exp(double{x} - top);
  const Result got = run(z, kVocab, {{0.5f, 0.9f, 0}}, {{.seed = 1}});
  ASSERT_GE(got.ids[0], 0);
  EXPECT_NEAR(got.logprobs[0], z[got.ids[0]] - (top + std::log(total)), 1e-5);
}

// Over many positions, each token is drawn about as often as its kept, renormalized probability.
TEST(Sample, DrawsFollowTheKeptDistribution) {
  constexpr int kVocab = 6, kDraws = 20000;
  const std::vector<float> row = {1.0f, 0.0f, 2.0f, -1.0f, 1.5f, -3.0f};
  const SamplingParams p{1.0f, 0.9f, 4};  // Top-4 drops tokens 3 and 5; top-p then drops 1.
  std::vector<float> z;
  std::vector<SamplerKey> keys;
  for (int i = 0; i < kDraws; ++i) {
    z.insert(z.end(), row.begin(), row.end());
    keys.push_back({.seed = 5, .query_id = 1, .position = static_cast<std::uint32_t>(i)});
  }
  std::vector<int> count(kVocab);
  std::vector<SamplingParams> params(kDraws, p);
  for (std::size_t first = 0; first < kDraws; first += 16) {
    const auto n = std::min<std::size_t>(16, kDraws - first);
    const Result got = run(slice(z, first * kVocab, n * kVocab), kVocab, slice(params, first, n),
                           slice(keys, first, n));
    for (const std::int32_t id : got.ids) ++count[id];
    ASSERT_EQ(got.kept[0], 3);
  }
  const double e0 = std::exp(1.0), e2 = std::exp(2.0), e4 = std::exp(1.5), s = e0 + e2 + e4;
  EXPECT_EQ(count[1] + count[3] + count[5], 0);
  for (const auto& [id, want] :
       {std::pair{0, e0 / s}, std::pair{2, e2 / s}, std::pair{4, e4 / s}}) {
    EXPECT_NEAR(count[id] / double{kDraws}, want, 0.015) << "token " << id;
  }
}

TEST(Sample, ARowWithANanAnInfinityOrNoFiniteLogitGivesMinusOne) {
  constexpr int kVocab = 2000;
  constexpr float kInf = std::numeric_limits<float>::infinity();
  std::vector<float> z(6 * kVocab, 0.5f);
  z[100] = std::numeric_limits<float>::quiet_NaN();
  std::fill(z.begin() + kVocab, z.begin() + 2 * kVocab, -kInf);
  z[3 * kVocab + 7] = kInf;
  z[4 * kVocab + 7] = kInf;
  const std::vector<SamplingParams> p = {{0.7f, 0.9f, 0}, {0.7f, 0.9f, 0}, {0.0f, 1.0f, 0},
                                         {0.7f, 1.0f, 0}, {0.0f, 1.0f, 0}, {0.0f, 1.0f, 0}};
  const Result got = run(z, kVocab, p, std::vector(6, SamplerKey{}));
  EXPECT_EQ(got.ids, (std::vector<std::int32_t>{-1, -1, 0, -1, -1, 0}));  // Row 2: the lowest ID.
  EXPECT_EQ(got.kept[0], 0);
  EXPECT_EQ(got.kept[3], 0);
  EXPECT_TRUE(std::isnan(got.logprobs[0]));
  EXPECT_TRUE(std::isnan(got.logprobs[3]));
}

// The kept count is the number of tokens HF leaves finite: a -inf logit is never kept.
TEST(Sample, TheKeptCountLeavesOutMinusInfinity) {
  std::vector<float> z(1000, 0.0f);
  for (int i = 0; i < 1000; i += 3) z[i] = -std::numeric_limits<float>::infinity();
  z[5] = 2.0f;
  z.insert(z.end(), z.begin(), z.end());  // Two rows.
  const std::vector<SamplingParams> p = {{1.0f, 1.0f, 0}, {1.0f, 1.0f, 900}};
  const Result got = run(z, 1000, p, std::vector(2, SamplerKey{}));
  EXPECT_EQ(got.kept, (std::vector<std::int32_t>{666, 666}));
  for (const std::int32_t id : got.ids) EXPECT_NE(id % 3, 0) << id;
}

// A temperature so small that z / T overflows is the limit T -> 0: greedy.
TEST(Sample, ATinyTemperatureIsGreedy) {
  std::vector<float> z(1000, 30.0f);
  z[17] = 31.0f;
  const Result got = run(z, 1000, {{1e-38f, 1.0f, 0}}, {SamplerKey{}});
  EXPECT_EQ(got.ids[0], 17);
  EXPECT_EQ(got.kept[0], 1);
}

TEST(SampleArgs, RefusesABadShape) {
  DeviceBuffer<float> f(16);
  DeviceBuffer<SamplingParams> p(1);
  DeviceBuffer<SamplerKey> k(1);
  DeviceBuffer<std::int32_t> ids(1);
  auto call = [&](int vocab, int rows, std::int32_t* out) {
    sample(f.get(), vocab, rows, p.get(), k.get(), nullptr, f.get(), SampleOutputs{.ids = out},
           nullptr);
  };
  EXPECT_THROW(call(0, 1, ids.get()), std::invalid_argument);
  EXPECT_THROW(call(16, 0, ids.get()), std::invalid_argument);
  EXPECT_THROW(call(16, 1, nullptr), std::invalid_argument);
  DeviceBuffer<float> logprobs(1);
  EXPECT_THROW(sample(f.get(), 16, 1, p.get(), k.get(), nullptr, f.get(),
                      SampleOutputs{.ids = ids.get(), .logprobs = logprobs.get()}, nullptr),
               std::invalid_argument);  // A logprob needs the log-sum-exp.
}

}  // namespace
