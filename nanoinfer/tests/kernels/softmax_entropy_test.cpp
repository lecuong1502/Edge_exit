#include "nanoinfer/kernels/softmax_entropy.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::softmax_entropy;
using nanoinfer::kernels::softmax_entropy_scratch_size;

struct Stats {
  std::vector<float> logsumexp, entropy;
};

Stats run(const std::vector<float>& logits, int vocab) {
  const int rows = static_cast<int>(logits.size()) / vocab;
  const DeviceBuffer<float> z(logits);
  DeviceBuffer<double> scratch(softmax_entropy_scratch_size(vocab, rows));
  DeviceBuffer<float> lse(rows), entropy(rows);
  softmax_entropy(z.get(), vocab, rows, scratch.get(), lse.get(), entropy.get(), nullptr);
  return {lse.host(), entropy.host()};
}

using SoftmaxEntropyGolden = GoldenKernel;

TEST_F(SoftmaxEntropyGolden, T1WithinTolerance) {
  const auto z = load("softmax_entropy/logits");
  const Stats s = run(z.to_float(), static_cast<int>(z.shape[1]));
  expect_close(load("softmax_entropy/logsumexp"), s.logsumexp);
  expect_close(load("softmax_entropy/entropy"), s.entropy);
}

TEST(SoftmaxEntropy, KnownDistributions) {
  constexpr int kVocab = 5000;  // Not a multiple of the chunk size.
  constexpr float kInf = std::numeric_limits<float>::infinity();
  std::vector<float> z(3 * kVocab, -7.0f);             // Row 0: uniform.
  std::fill(z.begin() + kVocab, z.end(), -kInf);       // Rows 1 and 2: masked, except
  z[kVocab + 4321] = 2.5f;                             // one token (row 1), or
  z[2 * kVocab + 17] = z[2 * kVocab + 4999] = 100.0f;  // two equal tokens (row 2).
  const Stats s = run(z, kVocab);
  EXPECT_FLOAT_EQ(s.entropy[0], std::log(5000.0f));
  EXPECT_FLOAT_EQ(s.logsumexp[0], std::log(5000.0f) - 7.0f);
  EXPECT_EQ(s.entropy[1], 0.0f);
  EXPECT_EQ(s.logsumexp[1], 2.5f);
  EXPECT_FLOAT_EQ(s.entropy[2], std::log(2.0f));
  EXPECT_FLOAT_EQ(s.logsumexp[2], 100.0f + std::log(2.0f));
}

TEST(SoftmaxEntropy, ANanLogitGivesNan) {
  std::vector<float> z(3000, 1.0f);
  z[2999] = std::numeric_limits<float>::quiet_NaN();
  const Stats s = run(z, 3000);
  EXPECT_TRUE(std::isnan(s.logsumexp[0]));
  EXPECT_TRUE(std::isnan(s.entropy[0]));
}

TEST(SoftmaxEntropy, ARowDoesNotDependOnTheOtherRows) {
  constexpr int kVocab = 151936, kRows = 5;
  std::mt19937 gen(30);
  std::normal_distribution<float> dist(0.0f, 4.0f);
  std::vector<float> z(static_cast<std::size_t>(kRows) * kVocab);
  for (float& v : z) v = dist(gen);
  const Stats all = run(z, kVocab);
  for (int r = 0; r < kRows; ++r) {
    const Stats one = run(slice(z, static_cast<std::size_t>(r) * kVocab, kVocab), kVocab);
    EXPECT_TRUE(same_bits(one.logsumexp, slice(all.logsumexp, r, 1))) << r;
    EXPECT_TRUE(same_bits(one.entropy, slice(all.entropy, r, 1))) << r;
  }
}

}  // namespace
