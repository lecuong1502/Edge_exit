#include "nanoinfer/kernels/argmax.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::argmax;

std::vector<std::int32_t> run(const std::vector<float>& logits, int vocab) {
  const DeviceBuffer<float> z(logits);
  DeviceBuffer<std::int32_t> ids(logits.size() / vocab);
  argmax(z.get(), vocab, static_cast<int>(ids.size()), ids.get(), nullptr);
  return ids.host();
}

using ArgmaxGolden = GoldenKernel;

TEST_F(ArgmaxGolden, T1MatchesTheLargestGoldenLogits) {
  for (const std::string name :
       {"lm_head/logits", "softmax_entropy/logits", "model/plain/logits"}) {
    SCOPED_TRACE(name);
    const auto golden = load(name);
    const auto z = golden.to_float();
    const int vocab = static_cast<int>(golden.shape[1]);
    std::vector<std::int32_t> want;
    for (auto row = z.begin(); row != z.end(); row += vocab) {
      want.push_back(static_cast<std::int32_t>(std::max_element(row, row + vocab) - row));
    }
    EXPECT_EQ(run(z, vocab), want);
  }
}

TEST(Argmax, ATieGoesToTheLowestId) {
  constexpr int kVocab = 5000;
  std::vector<float> z(2 * kVocab, -1.0f);
  z[4999] = z[1030] = z[7] = 3.0f;                                                  // Row 0.
  std::fill(z.begin() + kVocab, z.end(), -std::numeric_limits<float>::infinity());  // Row 1.
  EXPECT_EQ(run(z, kVocab), (std::vector<std::int32_t>{7, 0}));
  EXPECT_EQ(run({2.0f, 5.0f, 5.0f}, 3), std::vector<std::int32_t>{1});
}

TEST(Argmax, ANanLogitGivesMinusOne) {
  std::vector<float> z(3000, 1.0f);
  z[2999] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(run(z, 3000), std::vector<std::int32_t>{-1});
}

}  // namespace
