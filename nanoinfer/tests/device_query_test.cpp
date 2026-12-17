// GPU test (ctest label "gpu"): needs an sm_89 device at index 0.
#include "nanoinfer/device.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

TEST(QueryDevice, ReportsSupportedSm89Device) {
  const nanoinfer::DeviceInfo info = nanoinfer::query_device(0);
  EXPECT_FALSE(info.name.empty());
  EXPECT_EQ(nanoinfer::arch_name(info), "sm_89");
  EXPECT_GT(info.sm_count, 0);
  EXPECT_GT(info.total_memory_bytes, 0U);
  EXPECT_FALSE(nanoinfer::unsupported_reason(info).has_value());
}

TEST(QueryDevice, ThrowsOnInvalidIndex) {
  EXPECT_THROW(nanoinfer::query_device(1 << 20), std::runtime_error);
  // The failure must not be left for the next kernel launch to report as its own.
  EXPECT_EQ(cudaPeekAtLastError(), cudaSuccess);
}
