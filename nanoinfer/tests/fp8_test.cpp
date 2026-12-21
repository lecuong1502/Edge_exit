#include "nanoinfer/kernels/fp8.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <vector>

#include "nanoinfer/io/json.h"

namespace {

using namespace nanoinfer::kernels;

// E4M3 from its definition: bias 7, subnormals of 2^-9, no infinities.
double by_definition(int bits) {
  const int exponent = (bits >> 3) & 0xF, mantissa = bits & 7;
  const double magnitude =
      exponent == 0 ? std::ldexp(mantissa, -9) : std::ldexp(8 + mantissa, exponent - 10);
  return bits & 0x80 ? -magnitude : magnitude;
}

TEST(Fp8, ConvertsEveryValueExactly) {
  int nans = 0;
  for (int bits = 0; bits < 256; ++bits) {
    const Fp8 v{static_cast<std::uint8_t>(bits)};
    if (is_nan(v)) {
      ++nans;
      EXPECT_EQ(bits & 0x7F, 0x7F);
      continue;
    }
    EXPECT_EQ(to_float(v), by_definition(bits)) << bits;
    EXPECT_EQ(std::signbit(to_float(v)), (bits & 0x80) != 0) << bits;
  }
  EXPECT_EQ(nans, 2);
  EXPECT_EQ(to_float(Fp8{0x7E}), kFp8Max);
}

// Against a search over every E4M3 value, for every BF16 value in range.
TEST(Fp8, RoundsEveryBf16ValueToTheNearestWithTiesToEven) {
  for (std::uint32_t b = 0; b <= 0xFFFF; ++b) {
    const float f = to_float(Bf16{static_cast<std::uint16_t>(b)});
    if (!(std::abs(f) <= kFp8Max)) continue;
    int best = 0;  // Bits of the magnitude; an even mantissa is an even number here.
    for (int m = 1; m < 0x7F; ++m) {
      const double d = std::abs(by_definition(m) - std::abs(double(f)));
      const double d_best = std::abs(by_definition(best) - std::abs(double(f)));
      if (d < d_best || (d == d_best && m % 2 == 0)) best = m;
    }
    ASSERT_EQ(round_to_fp8(f), std::copysign(by_definition(best), f)) << f;
    ASSERT_EQ(std::signbit(round_to_fp8(f)), std::signbit(f)) << f;
  }
  EXPECT_TRUE(std::isnan(round_to_fp8(std::numeric_limits<float>::quiet_NaN())));
}

std::vector<Bf16> quantize(const std::vector<Bf16>& x) {
  std::uint16_t largest = 0;
  for (const Bf16 v : x) largest = std::max<std::uint16_t>(largest, v.bits & 0x7FFF);
  std::vector<Bf16> y;
  for (const Bf16 v : x) y.push_back(fp8_input_value(v, fp8_input_scale(Bf16{largest})));
  return y;
}

// tests/data/fp8_input.json is written from the oracle's fp8_input(), which a Python test holds to
// compressed-tensors bit for bit (docs/SPEC.md §6.8).
TEST(Fp8, QuantizesInputsAsTheOracleDoesBitForBit) {
  const auto doc = nanoinfer::io::JsonDocument::read_file(
      std::filesystem::path(EDGEEXIT_TEST_DATA_DIR) / "fp8_input.json");
  const auto rows = doc.root().at("rows");
  ASSERT_GE(rows.size(), 8u);
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const auto row = rows[r];
    SCOPED_TRACE(std::string(row.at("name").as_string()));
    const auto x_bits = row.at("x"), y_bits = row.at("y");
    ASSERT_EQ(x_bits.size(), y_bits.size());
    std::vector<Bf16> x;
    for (std::size_t i = 0; i < x_bits.size(); ++i) {
      x.push_back(Bf16{static_cast<std::uint16_t>(x_bits[i].as_int64())});
    }
    const auto y = quantize(x);
    for (std::size_t i = 0; i < y.size(); ++i) {
      ASSERT_EQ(y[i].bits, y_bits[i].as_int64()) << "x[" << i << "] = " << to_float(x[i]);
    }
  }
}

TEST(Fp8, ANanOrAnInfinityMakesItsRowNan) {
  for (const float bad :
       {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()}) {
    for (const Bf16 v : quantize({to_bf16(1.0f), to_bf16(bad), to_bf16(0.0f)})) {
      EXPECT_TRUE(std::isnan(to_float(v))) << bad;
    }
  }
}

}  // namespace
