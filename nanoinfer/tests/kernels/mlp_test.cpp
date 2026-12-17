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
  const int rows = static_cast<int>(x.size()) / w.gate.in;
  const DeviceBuffer<Bf16> d_x(x);
  DeviceBuffer<Bf16> scratch(mlp_scratch_size(w, rows)), y(x.size());
  mlp(w, d_x.get(), rows, scratch.get(), y.get(), nullptr);
  return y.host();
}

using MlpGolden = GoldenKernel;

TEST_F(MlpGolden, T1WithinToleranceAndBatchInvariant) {
  const auto gate = load("params/model.layers.0.mlp.gate_proj.weight");
  const int inter = static_cast<int>(gate.shape[0]), hidden = static_cast<int>(gate.shape[1]);
  const DeviceBuffer<Bf16> d_gate(bf16(gate));
  const DeviceBuffer<Bf16> d_up(bf16(load("params/model.layers.0.mlp.up_proj.weight")));
  const DeviceBuffer<Bf16> d_down(bf16(load("params/model.layers.0.mlp.down_proj.weight")));
  const MlpWeights w{.gate = {d_gate.get(), nullptr, hidden, inter},
                     .up = {d_up.get(), nullptr, hidden, inter},
                     .down = {d_down.get(), nullptr, inter, hidden}};
  expect_close(load("mlp/y"), run(w, bf16(load("mlp/x"))));

  const auto x = random_bf16(static_cast<std::size_t>(kMaxRows) * hidden, 13);
  const auto all = run(w, x);
  for (int r = 0; r < kMaxRows; ++r) {
    EXPECT_TRUE(same_bits(run(w, slice(x, r * hidden, hidden)), slice(all, r * hidden, hidden)))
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

}  // namespace
