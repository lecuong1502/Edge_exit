// CPU-only tests for the sm_89 support check (ADR-0003).
#include "nanoinfer/device.h"

#include <gtest/gtest.h>

namespace {

nanoinfer::DeviceInfo make_device(int major, int minor) {
  return nanoinfer::DeviceInfo{.name = "Test GPU",
                               .cc_major = major,
                               .cc_minor = minor,
                               .sm_count = 20,
                               .total_memory_bytes = 6ULL << 30};
}

TEST(UnsupportedReason, AcceptsSm89) {
  EXPECT_FALSE(nanoinfer::unsupported_reason(make_device(8, 9)).has_value());
}

TEST(UnsupportedReason, RejectsOtherArchitecturesAndNamesBoth) {
  for (auto [major, minor] : {std::pair{8, 6}, std::pair{8, 0}, std::pair{9, 0}, std::pair{7, 5}}) {
    auto reason = nanoinfer::unsupported_reason(make_device(major, minor));
    ASSERT_TRUE(reason.has_value()) << "sm_" << major << minor;
    EXPECT_NE(reason->find("sm_" + std::to_string(major) + std::to_string(minor)),
              std::string::npos)
        << *reason;
    EXPECT_NE(reason->find("sm_89"), std::string::npos) << *reason;
  }
}

}  // namespace
