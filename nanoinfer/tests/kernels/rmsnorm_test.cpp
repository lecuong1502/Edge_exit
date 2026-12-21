#include "nanoinfer/kernels/rmsnorm.h"

#include <gtest/gtest.h>

#include <cmath>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::rmsnorm;
using nanoinfer::kernels::to_bf16;

std::vector<Bf16> run(const std::vector<Bf16>& x, const std::vector<Bf16>& weight, int rows,
                      float eps) {
  const DeviceBuffer<Bf16> d_x(x), d_w(weight);
  DeviceBuffer<Bf16> y(x.size());
  rmsnorm(d_x.get(), d_w.get(), static_cast<int>(weight.size()), rows, eps, y.get(), nullptr);
  return y.host();
}

using RmsNormGolden = GoldenKernel;

TEST_F(RmsNormGolden, T1WithinTolerance) {
  const auto x = load("rmsnorm/x");
  const auto weight = load("params/model.layers.0.input_layernorm.weight");
  const auto eps = static_cast<float>(attr("rmsnorm", "eps"));
  expect_close(load("rmsnorm/y"), run(bf16(x), bf16(weight), static_cast<int>(x.shape[0]), eps));
}

// QK-norm is the same kernel, with each head's queries as a row.
class QNormGolden : public GoldenKernel {
 protected:
  void SetUp() override { open_golden(kQwen3); }
};

TEST_F(QNormGolden, T1WithinTolerance) {
  const auto x = load("q_norm/x");
  const auto weight = load("params/model.layers.0.self_attn.q_norm.weight");
  const auto eps = static_cast<float>(attr("q_norm", "eps"));
  expect_close(load("q_norm/y"), run(bf16(x), bf16(weight), static_cast<int>(x.shape[0]), eps));
}

TEST(RmsNorm, WorkedExample) {
  // mean(3², 4², 0, 0, 0) = 5, and eps = 4 makes the norm sqrt(9) = 3.
  const std::vector<Bf16> x = {to_bf16(3), to_bf16(4), to_bf16(0), to_bf16(0), to_bf16(0)};
  const std::vector<Bf16> w = {to_bf16(1), to_bf16(3), to_bf16(1), to_bf16(1), to_bf16(1)};
  EXPECT_EQ(to_floats(run(x, w, 1, 4.0f)), (std::vector<float>{1, 4, 0, 0, 0}));
}

TEST(RmsNorm, ARowDoesNotDependOnTheOtherRows) {
  constexpr int kHidden = 1536, kRows = 16;
  const auto x = random_bf16(kRows * kHidden, 2, 3.0f);
  const auto w = random_bf16(kHidden, 3);
  const auto all = run(x, w, kRows, 1e-6f);
  for (int r = 0; r < kRows; ++r) {
    EXPECT_TRUE(same_bits(run(slice(x, r * kHidden, kHidden), w, 1, 1e-6f),
                          slice(all, r * kHidden, kHidden)))
        << "row " << r;
  }
}

}  // namespace
