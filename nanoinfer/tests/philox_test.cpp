// Philox-4x32-10 and the sampler key (docs/SPEC.md §4.3), on the host. CUDA-free.
#include "nanoinfer/kernels/philox.h"

#include <gtest/gtest.h>

#include <stdexcept>

namespace {

using nanoinfer::kernels::Philox4;
using nanoinfer::kernels::philox4x32_10;
using nanoinfer::kernels::philox_words;
using nanoinfer::kernels::sampler_uniform;
using nanoinfer::kernels::SamplerKey;
using nanoinfer::kernels::side_branch_id;

void expect_words(const Philox4& got, const Philox4& want) {
  for (int i = 0; i < 4; ++i) EXPECT_EQ(got.v[i], want.v[i]) << "word " << i;
}

// Known-answer vectors of Philox-4x32-10, checked against cuRAND's curand_Philox4x32_10; the
// Python reference (tests/oracle/test_sampling.py) checks the same ones.
TEST(Philox, MatchesTheKnownAnswers) {
  expect_words(philox4x32_10({{0, 0, 0, 0}}, 0, 0),
               {{0x6627E8D5u, 0xE169C58Du, 0xBC57AC4Cu, 0x9B00DBD8u}});
  expect_words(philox4x32_10({{~0u, ~0u, ~0u, ~0u}}, ~0u, ~0u),
               {{0x408F276Du, 0x41C83B0Eu, 0xA20BC7C6u, 0x6D5451FDu}});
  expect_words(philox4x32_10({{0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u}}, 0xA4093822u,
                             0x299F31D0u),
               {{0xD16CFE09u, 0x94FDCCEBu, 0x5001E420u, 0x24126EA1u}});
}

TEST(Philox, TheKeyAndCounterFollowTheSpecLayout) {
  const SamplerKey k{.seed = 0x299F31D0A4093822u,
                     .query_id = 0x243F6A88u,
                     .position = 0x85A308D3u,
                     .branch_id = 0x0370734413198A2Eu};
  expect_words(philox_words(k), {{0xD16CFE09u, 0x94FDCCEBu, 0x5001E420u, 0x24126EA1u}});
  EXPECT_EQ(sampler_uniform(k), static_cast<float>(0xD16CFE09u >> 8) / 16777216.0f);
}

TEST(Philox, EveryPartOfTheKeyChangesTheDraw) {
  const SamplerKey base{.seed = 1, .query_id = 2, .position = 3, .branch_id = 4};
  for (SamplerKey k : {SamplerKey{2, 2, 3, 4}, SamplerKey{1, 3, 3, 4}, SamplerKey{1, 2, 4, 4},
                       SamplerKey{1, 2, 3, 5}, SamplerKey{1, 2, 3, 4 | (1ull << 40)}}) {
    EXPECT_NE(philox_words(k).v[0], philox_words(base).v[0]);
  }
  const float u = sampler_uniform({.seed = ~0ull, .query_id = ~0u, .position = ~0u});
  EXPECT_GE(u, 0.0f);
  EXPECT_LT(u, 1.0f);
}

TEST(Philox, ASideBranchIdPacksItsFields) {
  EXPECT_EQ(side_branch_id(2, 3, 5, 1000),
            (1ull << 63) | (2ull << 56) | (3ull << 48) | (5ull << 32) | 1000u);
  EXPECT_EQ(side_branch_id(127, 255, 65535, ~0u), ~0ull);
  EXPECT_THROW(side_branch_id(128, 0, 0, 0), std::invalid_argument);
  EXPECT_THROW(side_branch_id(1, 256, 0, 0), std::invalid_argument);
  EXPECT_THROW(side_branch_id(1, 0, 1u << 16, 0), std::invalid_argument);
}

}  // namespace
