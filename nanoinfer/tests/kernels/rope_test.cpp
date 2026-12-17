#include "nanoinfer/kernels/rope.h"

#include <gtest/gtest.h>

#include <cmath>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::rope;
using nanoinfer::kernels::rope_inv_freq;
using nanoinfer::kernels::to_bf16;

std::vector<Bf16> run(const std::vector<Bf16>& x, const std::vector<std::int32_t>& positions,
                      int heads, int head_dim, double theta) {
  DeviceBuffer<float> inv_freq(static_cast<std::size_t>(head_dim / 2));
  rope_inv_freq(theta, head_dim, inv_freq.get(), nullptr);
  const DeviceBuffer<Bf16> d_x(x);
  const DeviceBuffer<std::int32_t> d_pos(positions);
  DeviceBuffer<Bf16> y(x.size());
  rope(d_x.get(), d_pos.get(), inv_freq.get(), static_cast<int>(positions.size()), heads, head_dim,
       y.get(), nullptr);
  return y.host();
}

class RopeGolden : public GoldenKernel, public ::testing::WithParamInterface<const char*> {};

TEST_P(RopeGolden, T1WithinTolerance) {
  const std::string name = GetParam();
  const auto positions = i32(load(name + "/positions"));
  const double theta = attr(name, "theta");
  for (const std::string which : {"q", "k"}) {
    SCOPED_TRACE(which);
    const auto x = load(name + "/" + which);
    const auto y =
        run(bf16(x), positions, static_cast<int>(x.shape[1]), static_cast<int>(x.shape[2]), theta);
    expect_close(load(name + "/" + which + "_out"), y);
  }
}

INSTANTIATE_TEST_SUITE_P(Cases, RopeGolden, ::testing::Values("rope", "rope_long"),
                         [](const auto& info) { return std::string(info.param); });

TEST(Rope, RotatesEachPairByPositionTimesFrequency) {
  // head_dim 4, theta 100: pairs (0, 2) and (1, 3) turn by p and p/10 radians.
  const std::vector<Bf16> x = {to_bf16(1), to_bf16(1), to_bf16(0), to_bf16(0)};
  const auto y = to_floats(run(x, {2}, 1, 4, 100.0));
  EXPECT_NEAR(y[0], std::cos(2.0), 4e-3);
  EXPECT_NEAR(y[1], std::cos(0.2), 4e-3);
  EXPECT_NEAR(y[2], std::sin(2.0), 4e-3);
  EXPECT_NEAR(y[3], std::sin(0.2), 4e-3);
}

TEST(Rope, WorksInPlaceAndIndependentlyOfTheOtherRows) {
  constexpr int kHeads = 12, kDim = 128, kRows = 16;
  constexpr int kRow = kHeads * kDim;
  const auto x = random_bf16(kRows * kRow, 4);
  std::vector<std::int32_t> positions;
  for (int r = 0; r < kRows; ++r) positions.push_back(r * 2017);
  const auto all = run(x, positions, kHeads, kDim, 10000.0);
  for (int r = 0; r < kRows; ++r) {
    const auto one = run(slice(x, r * kRow, kRow), {positions[r]}, kHeads, kDim, 10000.0);
    EXPECT_TRUE(same_bits(one, slice(all, r * kRow, kRow))) << "row " << r;
  }

  DeviceBuffer<float> inv_freq(kDim / 2);
  rope_inv_freq(10000.0, kDim, inv_freq.get(), nullptr);
  const DeviceBuffer<std::int32_t> d_pos(positions);
  DeviceBuffer<Bf16> xy(x);
  rope(xy.get(), d_pos.get(), inv_freq.get(), kRows, kHeads, kDim, xy.get(), nullptr);
  EXPECT_TRUE(same_bits(xy.host(), all));
}

}  // namespace
