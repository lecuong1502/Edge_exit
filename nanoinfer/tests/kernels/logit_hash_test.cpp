#include "nanoinfer/kernels/logit_hash.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::logit_hash;

std::vector<std::uint64_t> device_hashes(const std::vector<float>& logits, int vocab) {
  const int rows = static_cast<int>(logits.size()) / vocab;
  const DeviceBuffer<float> z(logits);
  DeviceBuffer<std::uint64_t> h(rows);
  logit_hash(z.get(), vocab, rows, h.get(), nullptr);
  return h.host();
}

std::vector<float> random_logits(std::size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 3.0f);
  std::vector<float> z(n);
  for (float& x : z) x = dist(rng);
  return z;
}

// T1: the kernel and the host function against an independent NumPy implementation.
class LogitHashGolden : public GoldenKernel {};

TEST_F(LogitHashGolden, T1HashesAreExact) {
  const auto z = load("logit_hash/logits");
  const std::vector<float> logits = z.to_float();
  const int vocab = static_cast<int>(z.shape[1]);
  const auto want = load("logit_hash/hash").to_int64();
  const auto got = device_hashes(logits, vocab);
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t r = 0; r < want.size(); ++r) {
    EXPECT_EQ(got[r], static_cast<std::uint64_t>(want[r])) << "row " << r;
    EXPECT_EQ(logit_hash(std::span(logits).subspan(r * vocab, vocab)),
              static_cast<std::uint64_t>(want[r]))
        << "row " << r;
  }
}

TEST(LogitHash, TheKernelGivesTheReferenceHashOfEachRow) {
  for (const int vocab : {1, 31, 1000, 151936}) {
    const std::vector<float> z = random_logits(3 * static_cast<std::size_t>(vocab), vocab);
    const auto got = device_hashes(z, vocab);
    for (int r = 0; r < 3; ++r) {
      EXPECT_EQ(got[r], logit_hash(std::span(z).subspan(std::size_t(r) * vocab, vocab)))
          << vocab << " " << r;
    }
  }
}

TEST(LogitHash, AnyChangedBitChangesTheHash) {
  const std::vector<float> z = random_logits(151936, 1);
  const std::uint64_t base = logit_hash(z);
  for (const std::size_t i : {std::size_t{0}, std::size_t{77777}, z.size() - 1}) {
    for (const int bit : {0, 22, 31}) {
      std::vector<float> w = z;
      w[i] = std::bit_cast<float>(std::bit_cast<std::uint32_t>(w[i]) ^ (1u << bit));
      EXPECT_NE(logit_hash(w), base) << i << " " << bit;
    }
  }
  std::vector<float> zero(10, 0.0f), minus_zero(10, 0.0f);
  minus_zero[3] = -0.0f;
  EXPECT_NE(logit_hash(zero), logit_hash(minus_zero));
  std::vector<float> swapped = z;  // The hash depends on positions, not only on values.
  std::swap(swapped[1], swapped[2]);
  EXPECT_NE(logit_hash(swapped), base);
  EXPECT_NE(logit_hash(std::span(z).first(z.size() - 1)), base);
}

TEST(LogitHash, NanRowsHashByTheirBits) {
  std::vector<float> z(2 * 100, 1.0f);
  z[5] = std::numeric_limits<float>::quiet_NaN();
  z[105] = std::numeric_limits<float>::quiet_NaN();
  const auto got = device_hashes(z, 100);
  EXPECT_EQ(got[0], got[1]);
  EXPECT_EQ(got[0], logit_hash(std::span(z).first(100)));
}

TEST(LogitHashArgs, RefusesABadShape) {
  DeviceBuffer<float> z(4);
  DeviceBuffer<std::uint64_t> h(1);
  EXPECT_THROW(logit_hash(z.get(), 0, 1, h.get(), nullptr), std::invalid_argument);
  EXPECT_THROW(logit_hash(z.get(), 4, 0, h.get(), nullptr), std::invalid_argument);
}

}  // namespace
