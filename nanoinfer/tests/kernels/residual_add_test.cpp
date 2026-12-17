#include "nanoinfer/kernels/residual_add.h"

#include <gtest/gtest.h>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::residual_add;

using ResidualAddGolden = GoldenKernel;

TEST_F(ResidualAddGolden, T1WithinTolerance) {
  const auto h = load("residual_add/residual");
  const DeviceBuffer<Bf16> x(bf16(load("residual_add/x")));
  DeviceBuffer<Bf16> y(bf16(h));  // Written in place, as the graph does.
  residual_add(y.get(), x.get(), static_cast<int>(h.shape[1]), static_cast<int>(h.shape[0]),
               y.get(), nullptr);
  expect_close(load("residual_add/y"), y.host());
}

}  // namespace
