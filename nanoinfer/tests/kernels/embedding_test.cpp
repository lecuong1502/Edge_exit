#include "nanoinfer/kernels/embedding.h"

#include <gtest/gtest.h>

#include <cmath>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::embedding;

using EmbeddingGolden = GoldenKernel;

TEST_F(EmbeddingGolden, T1MatchesExactly) {
  const auto ids = i32(load("embedding/ids"));
  const auto weight = load("params/model.embed_tokens.weight");
  const int vocab = static_cast<int>(weight.shape[0]), hidden = static_cast<int>(weight.shape[1]);
  const DeviceBuffer<Bf16> w(bf16(weight));
  const DeviceBuffer<std::int32_t> d_ids(ids);
  DeviceBuffer<Bf16> y(ids.size() * weight.shape[1]);
  embedding(w.get(), vocab, hidden, d_ids.get(), static_cast<int>(ids.size()), y.get(), nullptr);
  expect_close(load("embedding/y"), y.host());
}

TEST(Embedding, AnIdOutsideTheVocabularyGivesNan) {
  const DeviceBuffer<Bf16> w(random_bf16(4 * 8, 1));
  const DeviceBuffer<std::int32_t> ids(std::vector<std::int32_t>{3, 4, -1});
  DeviceBuffer<Bf16> y(3 * 8);
  embedding(w.get(), 4, 8, ids.get(), 3, y.get(), nullptr);
  const auto got = to_floats(y.host());
  for (int i = 0; i < 8; ++i) EXPECT_FALSE(std::isnan(got[i])) << i;
  for (int i = 8; i < 24; ++i) EXPECT_TRUE(std::isnan(got[i])) << i;
}

}  // namespace
