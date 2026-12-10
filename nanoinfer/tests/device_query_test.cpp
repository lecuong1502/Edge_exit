// GPU test (ctest label "gpu"): needs an sm_89 device at index 0.
#include "nanoinfer/device.h"

#include <gtest/gtest.h>

TEST(QueryDevice, ReportsSupportedSm89Device) {
  const nanoinfer::DeviceInfo info = nanoinfer::query_device(0);
  EXPECT_FALSE(info.name.empty());
  EXPECT_EQ(info.cc_major, 8);
  EXPECT_EQ(info.cc_minor, 9);
  EXPECT_GT(info.sm_count, 0);
  EXPECT_GT(info.total_memory_bytes, 0U);
  EXPECT_FALSE(nanoinfer::unsupported_reason(info).has_value());
}

TEST(QueryDevice, ThrowsOnInvalidIndex) {
  EXPECT_THROW(nanoinfer::query_device(1 << 20), std::runtime_error);
}
