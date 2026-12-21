// The GEMVs of the quantized weight formats, W4, W3, and FP8, which share one kernel (label
// "gpu"). The layers of the real models are in quantized_layers_test.cpp.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

#include "kernels/support.h"
#include "nanoinfer/kernels/gemv_fp8.h"
#include "nanoinfer/kernels/gemv_w3.h"
#include "nanoinfer/kernels/gemv_w4.h"
#include "support/pack_bits.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::Fp8;
using nanoinfer::kernels::Fp8Linear;
using nanoinfer::kernels::gemv;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::kernels::to_bf16;
using nanoinfer::kernels::to_float;
using nanoinfer::kernels::W3Linear;
using nanoinfer::kernels::W4Group;
using nanoinfer::kernels::W4Linear;

constexpr int kGroupSize = 128;

// The FP8 value of an integer from -8 to 8, all of which E4M3 holds.
Fp8 to_fp8(int v) {
  const int m = std::abs(v);
  if (m == 0) return Fp8{0};
  const int e = std::ilogb(static_cast<float>(m));
  const int bits = (v < 0 ? 0x80 : 0) | ((e + 7) << 3) | ((m << 3 >> e) & 7);
  return Fp8{static_cast<std::uint8_t>(bits)};
}

// A random matrix of a format, with its integers kept unpacked for reference sums. FP8 (8 bits)
// takes the integers of W4 as its values, and has one scale per output.
struct Matrix {
  int bits, in, out;
  std::vector<int> q;     // [out, in]
  std::vector<int> zero;  // [out, in / 128]; all 0 but in W4.
  std::vector<Bf16> scale;

  // Scales are 2^-3 to 2^0 when `exact`, else random BF16 values.
  Matrix(int bits, int in, int out, unsigned seed, bool exact) : bits(bits), in(in), out(out) {
    std::mt19937 gen(seed);
    const int half = bits == 3 ? 4 : 8, groups = in / kGroupSize;
    std::uniform_int_distribution<int> integer(-half, half - 1), shift(0, 3);
    std::uniform_real_distribution<float> random_scale(0.001f, 0.1f);
    for (std::size_t i = 0; i < std::size_t(in) * out; ++i) q.push_back(integer(gen));
    for (int g = 0; g < out * groups; ++g) {
      zero.push_back(bits == 4 ? integer(gen) : 0);
      scale.push_back(to_bf16(exact ? std::ldexp(1.0f, -shift(gen)) : random_scale(gen)));
      if (bits == 8) scale[g] = scale[g / groups * groups];
    }
  }
};

std::vector<Bf16> run(const Matrix& m, const Bf16* bias, const std::vector<Bf16>& x) {
  const int rows = static_cast<int>(x.size()) / m.in;
  if (m.bits == 8) {
    std::vector<Fp8> weight;
    std::vector<Bf16> scales;
    for (const int q : m.q) weight.push_back(to_fp8(q));
    for (int o = 0; o < m.out; ++o) scales.push_back(m.scale[o * (m.in / kGroupSize)]);
    const DeviceBuffer<Fp8> d_weight(weight);
    const DeviceBuffer<Bf16> d_scales(scales), d_x(x);
    DeviceBuffer<Bf16> y(static_cast<std::size_t>(rows) * m.out);
    gemv(Fp8Linear{.weight = d_weight.get(),
                   .scales = d_scales.get(),
                   .bias = bias,
                   .in = m.in,
                   .out = m.out},
         d_x.get(), rows, y.get(), nullptr);
    return y.host();
  }
  const DeviceBuffer<std::uint32_t> words(pack_rows(m.q, m.out, m.in, m.bits));
  std::vector<W4Group> groups;
  for (std::size_t g = 0; g < m.scale.size(); ++g) {
    groups.push_back({m.scale[g], static_cast<std::int16_t>(m.zero[g])});
  }
  const DeviceBuffer<W4Group> d_groups(groups);
  const DeviceBuffer<Bf16> d_scale(m.scale), d_x(x);
  DeviceBuffer<Bf16> y(static_cast<std::size_t>(rows) * m.out);
  if (m.bits == 4) {
    gemv(W4Linear{.weight = words.get(),
                  .groups = d_groups.get(),
                  .bias = bias,
                  .in = m.in,
                  .out = m.out},
         d_x.get(), rows, y.get(), nullptr);
  } else {
    gemv(
        W3Linear{
            .weight = words.get(), .scales = d_scale.get(), .bias = bias, .in = m.in, .out = m.out},
        d_x.get(), rows, y.get(), nullptr);
  }
  return y.host();
}

// The parameter is the format's bits per weight.
class GemvQuantized : public ::testing::TestWithParam<int> {};

// Small integers times power-of-two scales: every step of the kernel is exact, so its output must
// be the true sum, rounded once.
TEST_P(GemvQuantized, GivesTheExactSumRoundedOnceWhenNothingElseRounds) {
  std::mt19937 gen(3);
  std::uniform_int_distribution<int> integer(-8, 8);
  for (const int in : {128, 384, 1536, 8960}) {  // Fewer chunks than lanes; ragged; full passes.
    SCOPED_TRACE(in);
    constexpr int kOut = 37, kRows = 3;
    const Matrix m(GetParam(), in, kOut, 20, /*exact=*/true);
    std::vector<Bf16> x, b;
    for (int i = 0; i < kRows * in; ++i) x.push_back(to_bf16(static_cast<float>(integer(gen))));
    for (int o = 0; o < kOut; ++o) b.push_back(to_bf16(static_cast<float>(integer(gen))));
    const DeviceBuffer<Bf16> d_b(b);
    std::vector<Bf16> want;
    for (int r = 0; r < kRows; ++r) {
      for (int o = 0; o < kOut; ++o) {
        double sum = to_float(b[o]);
        for (int i = 0; i < in; ++i) {
          const int g = o * (in / kGroupSize) + i / kGroupSize;
          sum +=
              double(m.q[o * in + i] - m.zero[g]) * to_float(m.scale[g]) * to_float(x[r * in + i]);
        }
        want.push_back(to_bf16(static_cast<float>(sum)));
      }
    }
    EXPECT_TRUE(same_bits(run(m, d_b.get(), x), want));
  }
}

// One output for one row, on the host, in the order gemv_w4.h, gemv_w3.h, and gemv_fp8.h document.
// With `chunks_reversed`, each lane takes its chunks in the opposite order.
float documented_sum(const Matrix& m, int o, const Bf16* x, bool chunks_reversed) {
  constexpr int kChunk = 16, kLanes = 32;
  const int chunks = m.in / kChunk;
  std::vector<float> lanes(kLanes, 0.0f);
  for (int i = 0; i < chunks; ++i) {
    const int c = chunks_reversed ? chunks - 1 - i : i;
    const int g = o * (m.in / kGroupSize) + c * kChunk / kGroupSize;
    float s = 0.0f;
    for (int j = c * kChunk; j < (c + 1) * kChunk; ++j) {
      s = std::fmaf(static_cast<float>(m.q[o * m.in + j] - m.zero[g]), to_float(x[j]), s);
    }
    lanes[c % kLanes] = std::fmaf(to_float(m.scale[g]), s, lanes[c % kLanes]);
  }
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    std::vector<float> next = lanes;
    for (int t = 0; t < kLanes; ++t) next[t] = lanes[t] + lanes[t ^ offset];
    lanes = next;
  }
  return lanes[0];
}

// Every trace rests on the reduction order, so it is pinned here bit for bit. Rounding to BF16
// would hide a change of order in an ordinary sum. So each input has a partner with the same x and
// the opposite weight: the true sum is 0, and the output is the rounding error of the order alone.
TEST_P(GemvQuantized, FollowsTheDocumentedReductionOrderBitForBit) {
  for (const int in : {1536, 8960}) {
    SCOPED_TRACE(in);
    constexpr int kOut = 37, kRows = 2;
    Matrix m(GetParam(), in, kOut, 28, /*exact=*/false);
    std::mt19937 gen(29);
    std::uniform_int_distribution<int> weight(-3, 3), exponent(-8, 8);
    std::normal_distribution<float> normal;
    std::vector<int> order(in);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), gen);
    const int groups = in / kGroupSize;
    for (int o = 0; o < kOut; ++o) {
      for (int g = 0; g < groups; ++g) {
        m.scale[o * groups + g] = m.scale[o * groups];
        m.zero[o * groups + g] /= 2;  // So that zero +- 3 is a 4-bit integer.
      }
      for (int i = 0; i < in; i += 2) {
        const int a = order[i], b = order[i + 1], w = weight(gen);
        m.q[o * in + a] = m.zero[o * groups + a / kGroupSize] + w;
        m.q[o * in + b] = m.zero[o * groups + b / kGroupSize] - w;
      }
    }
    std::vector<Bf16> x(kRows * in);
    for (int r = 0; r < kRows; ++r) {
      for (int i = 0; i < in; i += 2) {
        const Bf16 v = to_bf16(std::ldexp(normal(gen), exponent(gen)));
        x[r * in + order[i]] = x[r * in + order[i + 1]] = v;
      }
    }
    std::vector<Bf16> want, reversed;
    for (int r = 0; r < kRows; ++r) {
      for (int o = 0; o < kOut; ++o) {
        want.push_back(to_bf16(documented_sum(m, o, x.data() + r * in, false) + 0.0f));
        reversed.push_back(to_bf16(documented_sum(m, o, x.data() + r * in, true) + 0.0f));
      }
    }
    EXPECT_FALSE(same_bits(reversed, want)) << "the test cannot tell two orders apart";
    EXPECT_TRUE(same_bits(run(m, nullptr, x), want));
  }
}

TEST_P(GemvQuantized, WithoutABiasAddsNothing) {
  const Matrix m(GetParam(), 256, 40, 21, /*exact=*/false);
  const auto x = random_bf16(256 * 2, 22);
  const DeviceBuffer<Bf16> zero(std::vector<Bf16>(40, Bf16{0}));
  EXPECT_TRUE(same_bits(run(m, nullptr, x), run(m, zero.get(), x)));
}

// ADR-0003: whatever the number of rows, and wherever a row sits among them, its bits match.
TEST_P(GemvQuantized, ARowIsBitwiseIdenticalAtEveryBatchSize) {
  constexpr int kIn = 1536, kOut = 515;
  const Matrix m(GetParam(), kIn, kOut, 23, /*exact=*/false);
  const DeviceBuffer<Bf16> b(random_bf16(kOut, 24));
  const auto x = random_bf16(kMaxRows * kIn, 25);
  std::vector<Bf16> alone;
  for (int r = 0; r < kMaxRows; ++r) {
    const auto y = run(m, b.get(), slice(x, r * kIn, kIn));
    alone.insert(alone.end(), y.begin(), y.end());
  }
  for (int rows = 2; rows <= kMaxRows; ++rows) {
    const int first = kMaxRows - rows;  // So each row also moves within the batch.
    EXPECT_TRUE(same_bits(run(m, b.get(), slice(x, first * kIn, rows * kIn)),
                          slice(alone, first * kOut, rows * kOut)))
        << rows << " rows";
  }
}

TEST_P(GemvQuantized, ANanInputGivesANanRowAndLeavesTheOthers) {
  const Matrix m(GetParam(), 128, 33, 26, /*exact=*/false);
  auto x = random_bf16(128 * 2, 27);
  const auto clean = run(m, nullptr, x);
  x[128 + 77] = Bf16{nanoinfer::kernels::kBf16NanBits};
  const auto y = run(m, nullptr, x);
  EXPECT_TRUE(same_bits(slice(y, 0, 33), slice(clean, 0, 33)));
  for (int o = 0; o < 33; ++o) EXPECT_TRUE(std::isnan(to_float(y[33 + o]))) << o;
}

TEST_P(GemvQuantized, RefusesUnsupportedShapes) {
  DeviceBuffer<std::uint32_t> w(64);
  DeviceBuffer<W4Group> g(8);
  DeviceBuffer<Bf16> x(256), y(64), scales(8);
  auto call = [&](int in, int out, int rows, int offset = 0) {
    if (GetParam() == 8) {
      gemv(Fp8Linear{.weight = reinterpret_cast<const Fp8*>(w.get()),
                     .scales = scales.get(),
                     .bias = nullptr,
                     .in = in,
                     .out = out},
           x.get() + offset, rows, y.get(), nullptr);
    } else if (GetParam() == 4) {
      gemv(W4Linear{.weight = w.get(), .groups = g.get(), .bias = nullptr, .in = in, .out = out},
           x.get() + offset, rows, y.get(), nullptr);
    } else {
      gemv(
          W3Linear{
              .weight = w.get(), .scales = scales.get(), .bias = nullptr, .in = in, .out = out},
          x.get() + offset, rows, y.get(), nullptr);
    }
  };
  EXPECT_NO_THROW(call(128, 1, 1));
  // `in` is not a multiple of 128, or for FP8 of 16.
  EXPECT_THROW(call(GetParam() == 8 ? 24 : 64, 1, 1), std::invalid_argument);
  EXPECT_THROW(call(0, 1, 1), std::invalid_argument);
  EXPECT_THROW(call(128, 0, 1), std::invalid_argument);
  EXPECT_THROW(call(128, 1, 0), std::invalid_argument);
  EXPECT_THROW(call(128, 1, kMaxRows + 1), std::invalid_argument);
  EXPECT_THROW(call(128, 1, 1, 1), std::invalid_argument);  // Misaligned x.
}

INSTANTIATE_TEST_SUITE_P(Formats, GemvQuantized, ::testing::Values(4, 3, 8), [](const auto& info) {
  return (info.param == 8 ? "FP" : "W") + std::to_string(info.param);
});

// Each output has one weight that is not 0, so it must be that weight, whatever its value and
// place in the row.
TEST(GemvFp8, ReadsEveryValueAtEveryPlaceOfAChunk) {
  constexpr int kIn = 256;
  std::vector<Fp8> weight(256 * kIn, Fp8{0});
  std::vector<float> want;
  for (int bits = 0; bits < 256; ++bits) {
    Fp8 v{static_cast<std::uint8_t>(bits)};
    if (is_nan(v)) v = Fp8{0};
    weight[bits * kIn + bits * 7 % kIn] = v;
    want.push_back(to_float(v) * 0.5f);
  }
  const DeviceBuffer<Fp8> d_weight(weight);
  const DeviceBuffer<Bf16> scales(std::vector<Bf16>(256, to_bf16(0.5f)));
  const DeviceBuffer<Bf16> x(std::vector<Bf16>(kIn, to_bf16(1.0f)));
  DeviceBuffer<Bf16> y(256);
  gemv(
      Fp8Linear{
          .weight = d_weight.get(), .scales = scales.get(), .bias = nullptr, .in = kIn, .out = 256},
      x.get(), 1, y.get(), nullptr);
  const auto got = y.host();
  for (int bits = 0; bits < 256; ++bits) EXPECT_EQ(to_float(got[bits]), want[bits]) << bits;
}

}  // namespace
