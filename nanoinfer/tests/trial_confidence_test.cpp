// When a trial answer ends, and how sure it is (docs/SPEC.md §6.4): CUDA-free, built and tested by
// CI.
#include "nanoinfer/signals/trial_confidence.h"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace {

using nanoinfer::io::StopTable;
using nanoinfer::signals::Mean;
using nanoinfer::signals::stops;
using nanoinfer::signals::trial_confidence;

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

TEST(TrialConfidence, IsTheMeanProbabilityAfterTheFirstToken) {
  const std::vector<float> logprobs = {std::log(0.01f), std::log(0.9f), std::log(0.4f)};
  EXPECT_NEAR(trial_confidence(logprobs, Mean::kArithmetic), 0.65, 1e-6);
  EXPECT_NEAR(trial_confidence(logprobs, Mean::kGeometric), 0.6, 1e-6);
  EXPECT_EQ(trial_confidence(std::vector<float>{0.0f, 0.0f}, Mean::kGeometric), 1.0f);
}

TEST(TrialConfidence, IsZeroWithoutASecondToken) {
  EXPECT_EQ(trial_confidence(std::vector<float>{0.0f}, Mean::kArithmetic), 0.0f);
  EXPECT_EQ(trial_confidence(std::vector<float>{0.0f}, Mean::kGeometric), 0.0f);
}

}  // namespace
