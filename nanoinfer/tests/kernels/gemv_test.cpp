#include "nanoinfer/kernels/gemv.h"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::gemv;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::kernels::Linear;
using nanoinfer::kernels::to_float;

template <typename Out>
std::vector<Out> run(const DeviceBuffer<Bf16>& w, const Bf16* bias, int in, int out,
                     const std::vector<Bf16>& x) {
  const int rows = static_cast<int>(x.size()) / in;
  const DeviceBuffer<Bf16> d_x(x);
  DeviceBuffer<Out> y(static_cast<std::size_t>(rows) * out);
  gemv(Linear{.weight = w.get(), .bias = bias, .in = in, .out = out}, d_x.get(), rows, y.get(),
       nullptr);
  return y.host();
}

using LmHeadGolden = GoldenKernel;

TEST_F(LmHeadGolden, T1WithinTolerance) {
  const auto weight = load("params/lm_head.weight");
  const DeviceBuffer<Bf16> w(bf16(weight));
  const auto y = run<float>(w, nullptr, static_cast<int>(weight.shape[1]),
                            static_cast<int>(weight.shape[0]), bf16(load("lm_head/h")));
  expect_close(load("lm_head/logits"), y);
}

using QProjGolden = GoldenKernel;

TEST_F(QProjGolden, T1WithinToleranceWithBias) {
  const auto weight = load("params/model.layers.0.self_attn.q_proj.weight");
  const DeviceBuffer<Bf16> w(bf16(weight));
  const DeviceBuffer<Bf16> b(bf16(load("params/model.layers.0.self_attn.q_proj.bias")));
  const auto y = run<Bf16>(w, b.get(), static_cast<int>(weight.shape[1]),
                           static_cast<int>(weight.shape[0]), bf16(load("q_proj/x")));
  expect_close(load("q_proj/y"), y);
}

// Input sizes the golden set does not have, against a double-precision CPU sum.
TEST(Gemv, MatchesAReferenceSumWithBias) {
  for (const int in : {8, 264, 1536}) {  // Fewer inputs than lanes; a ragged tail; full passes.
    SCOPED_TRACE(in);
    constexpr int kOut = 37, kRows = 3;
    const auto w = random_bf16(static_cast<std::size_t>(in) * kOut, 5, 0.1f);
    const auto b = random_bf16(kOut, 6);
    const auto x = random_bf16(static_cast<std::size_t>(in) * kRows, 7);
    const DeviceBuffer<Bf16> d_w(w), d_b(b);
    const auto y = run<float>(d_w, d_b.get(), in, kOut, x);
    for (int r = 0; r < kRows; ++r) {
      for (int o = 0; o < kOut; ++o) {
        double want = to_float(b[o]);
        for (int i = 0; i < in; ++i)
          want += double{to_float(w[o * in + i])} * to_float(x[r * in + i]);
        ASSERT_NEAR(y[r * kOut + o], want, 2e-5) << "row " << r << ", output " << o;
      }
    }
  }
}

TEST(Gemv, Bf16OutputIsTheRoundedFp32Output) {
  const DeviceBuffer<Bf16> w(random_bf16(1536 * 64, 8, 0.1f));
  const auto x = random_bf16(1536 * 2, 9);
  std::vector<Bf16> rounded;
  for (float v : run<float>(w, nullptr, 1536, 64, x)) {
    rounded.push_back(nanoinfer::kernels::to_bf16(v));
  }
  EXPECT_TRUE(same_bits(run<Bf16>(w, nullptr, 1536, 64, x), rounded));
}

// ADR-0003: whatever the number of rows, and wherever a row sits among them, its bits match.
TEST(Gemv, ARowIsBitwiseIdenticalAtEveryBatchSize) {
  constexpr int kIn = 1536, kOut = 515;
  const DeviceBuffer<Bf16> w(random_bf16(kIn * kOut, 10, 0.1f)), b(random_bf16(kOut, 11));
  const auto x = random_bf16(kMaxRows * kIn, 12);
  std::vector<float> alone;
  for (int r = 0; r < kMaxRows; ++r) {
    const auto y = run<float>(w, b.get(), kIn, kOut, slice(x, r * kIn, kIn));
    alone.insert(alone.end(), y.begin(), y.end());
  }
  for (int rows = 2; rows <= kMaxRows; ++rows) {
    const int first = kMaxRows - rows;  // So each row also moves within the batch.
    EXPECT_TRUE(same_bits(run<float>(w, b.get(), kIn, kOut, slice(x, first * kIn, rows * kIn)),
                          slice(alone, first * kOut, rows * kOut)))
        << rows << " rows";
  }
}

TEST(Gemv, RefusesUnsupportedShapes) {
  DeviceBuffer<Bf16> w(64), x(64), y(64);
  auto call = [&](int in, int out, int rows) {
    gemv(Linear{.weight = w.get(), .bias = nullptr, .in = in, .out = out}, x.get(), rows, y.get(),
         nullptr);
  };
  EXPECT_THROW(call(12, 1, 1), std::invalid_argument);  // `in` is not a multiple of 8.
  EXPECT_THROW(call(8, 1, 0), std::invalid_argument);
  EXPECT_THROW(call(8, 1, kMaxRows + 1), std::invalid_argument);
}

}  // namespace
