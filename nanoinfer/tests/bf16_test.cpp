#include "nanoinfer/kernels/bf16.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

using nanoinfer::kernels::Bf16;
using nanoinfer::kernels::to_bf16;
using nanoinfer::kernels::to_float;

std::uint16_t round_bits(std::uint32_t f32_bits) {
  return to_bf16(std::bit_cast<float>(f32_bits)).bits;
}

TEST(Bf16, EveryNonNanValueSurvivesARoundTrip) {
  for (std::uint32_t b = 0; b <= 0xFFFF; ++b) {
    const Bf16 v{static_cast<std::uint16_t>(b)};
    if (std::isnan(to_float(v))) {
      EXPECT_TRUE(std::isnan(to_float(to_bf16(to_float(v))))) << b;
    } else {
      ASSERT_EQ(to_bf16(to_float(v)).bits, b);
    }
  }
}

TEST(Bf16, RoundsToNearestWithTiesToEven) {
  EXPECT_EQ(round_bits(0x3F807FFF), 0x3F80);  // Just below the tie: down.
  EXPECT_EQ(round_bits(0x3F808000), 0x3F80);  // Tie, even below: down.
  EXPECT_EQ(round_bits(0x3F808001), 0x3F81);  // Just above the tie: up.
  EXPECT_EQ(round_bits(0x3F818000), 0x3F82);  // Tie, odd below: up.
  EXPECT_EQ(round_bits(0xBF818000), 0xBF82);  // Symmetric for negative values.
  EXPECT_EQ(round_bits(0x3FFFFFFF), 0x4000);  // The carry reaches the exponent.
}

TEST(Bf16, HandlesTheEndsOfTheRange) {
  EXPECT_EQ(to_bf16(std::numeric_limits<float>::max()).bits, 0x7F80);  // Rounds to infinity.
  EXPECT_EQ(to_bf16(-std::numeric_limits<float>::infinity()).bits, 0xFF80);
  EXPECT_EQ(to_bf16(-0.0f).bits, 0x8000);
  // A NaN whose payload sits only in the low 16 bits must not turn into infinity.
  EXPECT_TRUE(std::isnan(to_float(to_bf16(std::bit_cast<float>(0x7F800001u)))));
}

}  // namespace
