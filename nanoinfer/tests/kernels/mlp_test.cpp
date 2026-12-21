#include "nanoinfer/kernels/mlp.h"

#include <gtest/gtest.h>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::kernels::Linear;
using nanoinfer::kernels::mlp;
using nanoinfer::kernels::mlp_scratch_size;
using nanoinfer::kernels::MlpWeights;

std::vector<Bf16> run(const MlpWeights& w, const std::vector<Bf16>& x) {
  const int rows = static_cast<int>(x.size()) / nanoinfer::kernels::in_features(w.gate);
  const DeviceBuffer<Bf16> d_x(x);
  DeviceBuffer<Bf16> scratch(mlp_scratch_size(w, rows)), y(x.size());
  mlp(w, d_x.get(), rows, scratch.get(), y.get(), nullptr);
  return y.host();
}

using MlpGolden = GoldenKernel;

TEST_F(MlpGolden, T1WithinTolerance) {
  const auto gate = load("params/model.layers.0.mlp.gate_proj.weight");
  const int inter = static_cast<int>(gate.shape[0]), hidden = static_cast<int>(gate.shape[1]);
  const DeviceBuffer<Bf16> d_gate(bf16(gate));
  const DeviceBuffer<Bf16> d_up(bf16(load("params/model.layers.0.mlp.up_proj.weight")));
  const DeviceBuffer<Bf16> d_down(bf16(load("params/model.layers.0.mlp.down_proj.weight")));
  const MlpWeights w{.gate = Linear{d_gate.get(), nullptr, hidden, inter},
                     .up = Linear{d_up.get(), nullptr, hidden, inter},
                     .down = Linear{d_down.get(), nullptr, inter, hidden}};
  expect_close(load("mlp/y"), run(w, bf16(load("mlp/x"))));
}

TEST(Mlp, ARowDoesNotDependOnTheOtherRows) {
  constexpr int kHidden = 256, kInter = 1024;
  const DeviceBuffer<Bf16> gate(random_bf16(kHidden * kInter, 13, 0.1f));
  const DeviceBuffer<Bf16> up(random_bf16(kHidden * kInter, 14, 0.1f));
  const DeviceBuffer<Bf16> down(random_bf16(kHidden * kInter, 15, 0.1f));
  const MlpWeights w{.gate = Linear{gate.get(), nullptr, kHidden, kInter},
                     .up = Linear{up.get(), nullptr, kHidden, kInter},
                     .down = Linear{down.get(), nullptr, kInter, kHidden}};
  const auto x = random_bf16(kMaxRows * kHidden, 16);
  const auto all = run(w, x);
  for (int r = 0; r < kMaxRows; ++r) {
    EXPECT_TRUE(same_bits(run(w, slice(x, r * kHidden, kHidden)), slice(all, r * kHidden, kHidden)))
        << "row " << r;
  }
}

TEST(Mlp, RefusesWeightsThatDoNotFitTogether) {
  DeviceBuffer<Bf16> b(64);
  const Linear a8x8{b.get(), nullptr, 8, 8}, a8x16{b.get(), nullptr, 8, 16};
  EXPECT_THROW(mlp({a8x8, a8x16, a8x8}, b.get(), 1, b.get(), b.get(), nullptr),
               std::invalid_argument);
  EXPECT_THROW(mlp({a8x16, a8x16, a8x8}, b.get(), 1, b.get(), b.get(), nullptr),
               std::invalid_argument);
}

TEST(Mlp, ChecksEveryArgumentBeforeLaunchingAnything) {
  const DeviceBuffer<Bf16> w(random_bf16(8 * 16, 17)), x(random_bf16(8, 18));
  DeviceBuffer<Bf16> scratch(64), y(8);
  const auto untouched = scratch.host();
  // gemv() cannot take 12 inputs, which only the last of the three products has.
  const Linear in{w.get(), nullptr, 8, 12}, out{w.get(), nullptr, 12, 8};
  EXPECT_THROW(mlp({in, in, out}, x.get(), 1, scratch.get(), y.get(), nullptr),
               std::invalid_argument);
  // Misaligned scratch.
  const Linear in16{w.get(), nullptr, 8, 16}, out16{w.get(), nullptr, 16, 8};
  EXPECT_THROW(mlp({in16, in16, out16}, x.get(), 1, scratch.get() + 1, y.get(), nullptr),
               std::invalid_argument);
  EXPECT_TRUE(same_bits(scratch.host(), untouched));
}

}  // namespace
