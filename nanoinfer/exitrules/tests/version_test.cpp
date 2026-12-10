#include "exitrules/version.h"

#include <gtest/gtest.h>

#include <string_view>

TEST(ExitRulesVersion, MatchesProjectVersion) {
  EXPECT_EQ(exitrules::version(), std::string_view(EDGEEXIT_TEST_EXPECTED_VERSION));
}
