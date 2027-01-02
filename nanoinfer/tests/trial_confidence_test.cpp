// How sure a trial answer is (docs/SPEC.md §6.4): CUDA-free, built and tested by CI.
#include "nanoinfer/signals/trial_confidence.h"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace {

using nanoinfer::signals::Mean;
using nanoinfer::signals::trial_confidence;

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
