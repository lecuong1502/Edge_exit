// Smoke test: exitrules builds and links without CUDA (ADR-0004), which is what CI checks.
#include "exitrules/version.h"

#include <gtest/gtest.h>

TEST(ExitRulesSmoke, LinksWithoutCudaAndReportsVersion) {
  EXPECT_FALSE(exitrules::version().empty());
}
