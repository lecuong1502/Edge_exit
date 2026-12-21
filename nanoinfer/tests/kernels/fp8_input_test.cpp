#include "nanoinfer/kernels/fp8_input.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::fp8_input;
using nanoinfer::kernels::fp8_input_scale;
using nanoinfer::kernels::fp8_input_value;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::kernels::to_bf16;
using nanoinfer::kernels::to_float;

// The rule itself is tested against the oracle in fp8_test.cpp; here, the kernel against the rule.
std::vector<Bf16> on_host(const std::vector<Bf16>& x, int in) {
  std::vector<Bf16> y;
  for (std::size_t row = 0; row < x.size(); row += in) {
    std::uint16_t largest = 0;
    for (int i = 0; i < in; ++i) {
      largest = std::max<std::uint16_t>(largest, x[row + i].bits & 0x7FFF);
    }
    const Bf16 s = fp8_input_scale(Bf16{largest});
    for (int i = 0; i < in; ++i) y.push_back(fp8_input_value(x[row + i], s));
  }
  return y;
}

TEST(Fp8Input, FollowsTheRuleForEveryRowAloneAndInPlace) {
  for (const int in : {1, 100, 1536, 8960}) {
    SCOPED_TRACE(in);
    std::vector<Bf16> x;
    for (int r = 0; r < kMaxRows; ++r) {  // Rows of very different sizes; one is zero.
      const auto row = random_bf16(in, 40 + r, r == 3 ? 0.0f : std::ldexp(1.0f, 3 * r - 20));
      x.insert(x.end(), row.begin(), row.end());
    }
    const auto want = on_host(x, in);
    for (const int rows : {1, 5, kMaxRows}) {
      const DeviceBuffer<Bf16> d_x(slice(x, 0, rows * in));
      DeviceBuffer<Bf16> y(rows * in);
      fp8_input(d_x.get(), in, rows, y.get(), nullptr);
      EXPECT_TRUE(same_bits(y.host(), slice(want, 0, rows * in))) << rows << " rows";
    }
    DeviceBuffer<Bf16> both(x);
    fp8_input(both.get(), in, kMaxRows, both.get(), nullptr);
    EXPECT_TRUE(same_bits(both.host(), want)) << "in place";
  }
}

TEST(Fp8Input, ANanMakesItsRowNanAndLeavesTheOthers) {
  constexpr int kIn = 1000;
  auto x = random_bf16(3 * kIn, 60);
  const auto clean = on_host(x, kIn);
  x[kIn + 777] = Bf16{nanoinfer::kernels::kBf16NanBits};
  const DeviceBuffer<Bf16> d_x(x);
  DeviceBuffer<Bf16> y(x.size());
  fp8_input(d_x.get(), kIn, 3, y.get(), nullptr);
  const auto got = y.host();
  EXPECT_TRUE(same_bits(slice(got, 0, kIn), slice(clean, 0, kIn)));
  EXPECT_TRUE(same_bits(slice(got, 2 * kIn, kIn), slice(clean, 2 * kIn, kIn)));
  for (int i = 0; i < kIn; ++i) ASSERT_TRUE(std::isnan(to_float(got[kIn + i]))) << i;
}

TEST(Fp8Input, RefusesUnsupportedShapes) {
  DeviceBuffer<Bf16> x(16);
  auto call = [&](int in, int rows) { fp8_input(x.get(), in, rows, x.get(), nullptr); };
  EXPECT_THROW(call(0, 1), std::invalid_argument);
  EXPECT_THROW(call(1, 0), std::invalid_argument);
  EXPECT_THROW(call(1, kMaxRows + 1), std::invalid_argument);
}

}  // namespace
