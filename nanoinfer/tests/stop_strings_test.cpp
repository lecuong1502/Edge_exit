// Finding stop strings over token IDs (docs/SPEC.md §6.2): CUDA-free, built and tested by CI.
#include "nanoinfer/signals/stop_strings.h"

#include <gtest/gtest.h>

#include <vector>

namespace {

using nanoinfer::io::StopTable;
using nanoinfer::signals::stops;

using Ids = std::vector<std::int32_t>;

TEST(StopTable, StopsOnceAStopStringHasOccurred) {
  // For "}.": 1 is "}", 2 is ".", 3 is "}.".
  const StopTable table{.states = 2, .next = {{1, {1, 1}}, {2, {0, -1}}, {3, {-1, -1}}}};
  EXPECT_FALSE(stops(table, Ids{}));
  EXPECT_FALSE(stops(table, Ids{7, 1}));
  EXPECT_TRUE(stops(table, Ids{7, 1, 2}));
  EXPECT_TRUE(stops(table, Ids{1, 1, 2}));
  EXPECT_FALSE(stops(table, Ids{1, 7, 2}));  // Something in between.
  EXPECT_TRUE(stops(table, Ids{3}));
  EXPECT_TRUE(stops(table, Ids{3, 7}));  // It stays found.
}

}  // namespace
