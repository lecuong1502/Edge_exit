// T7 (docs/SPEC.md §9): stopping rules on synthetic signal sequences.
#include "exitrules/rules.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace exitrules;

// The index of the first score at which the rule exits.
std::optional<int> exit_index(StoppingRule& rule, const std::vector<float>& scores) {
  for (std::size_t i = 0; i < scores.size(); ++i) {
    const auto p = static_cast<std::int64_t>(10 * (i + 1));
    if (rule.should_exit({.position = p, .exit_position = p, .score = scores[i], .answer = {}})) {
      return static_cast<int>(i);
    }
  }
  return std::nullopt;
}

std::optional<int> exit_index(const RuleParams& params, const std::vector<float>& scores) {
  return exit_index(*make_rule(params), scores);
}

using Answers = std::vector<std::vector<std::int32_t>>;

std::optional<int> exit_index(StoppingRule& rule, const Answers& answers) {
  for (std::size_t i = 0; i < answers.size(); ++i) {
    // A copy that is gone afterwards, as online: the rule must not keep the span.
    const std::vector<std::int32_t> answer = answers[i];
    if (rule.should_exit({.position = 1, .exit_position = 1, .score = 0, .answer = answer})) {
      return static_cast<int>(i);
    }
  }
  return std::nullopt;
}

std::string error_of(const RuleParams& params) {
  try {
    (void)make_rule(params);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

TEST(Rules, NeverNeverExits) { EXPECT_EQ(exit_index(Never{}, {0, 1, 100}), std::nullopt); }

TEST(Rules, BudgetExitsAfterThatManyTokens) {
  const auto rule = make_rule(Budget{3});
  EXPECT_FALSE(rule->should_exit({.position = 1, .exit_position = 1, .score = 0, .answer = {}}));
  EXPECT_FALSE(rule->should_exit({.position = 2, .exit_position = 2, .score = 0, .answer = {}}));
  EXPECT_TRUE(rule->should_exit({.position = 3, .exit_position = 3, .score = 0, .answer = {}}));
}

TEST(Rules, KIdenticalNeedsAnUnbrokenRunOfEqualAnswers) {
  EXPECT_EQ(exit_index(*make_rule(KIdentical{3}), Answers{{4}, {4}, {5}, {5}, {5}}), 4);
  EXPECT_EQ(exit_index(*make_rule(KIdentical{3}), Answers{{4}, {4}, {5}, {4}, {4}}), std::nullopt);
  EXPECT_EQ(exit_index(*make_rule(KIdentical{2}), Answers{{4, 1}, {4}, {4, 1}, {4, 1}}), 3);
  EXPECT_EQ(exit_index(*make_rule(KIdentical{1}), Answers{{}, {4}}), 1);
}

TEST(Rules, KIdenticalDoesNotCountEmptyAnswersAndTheyBreakTheRun) {
  EXPECT_EQ(exit_index(*make_rule(KIdentical{2}), Answers{{}, {}, {}}), std::nullopt);
  EXPECT_EQ(exit_index(*make_rule(KIdentical{2}), Answers{{4}, {}, {4}, {4}}), 3);
}

TEST(Rules, ThresholdIsStrict) {
  EXPECT_EQ(exit_index(Threshold{0.5}, {0.25f, 0.5f, 0.75f, 1.0f}), 2);
  EXPECT_EQ(exit_index(Threshold{0.5}, {0.25f, 0.5f}), std::nullopt);
}

TEST(Rules, ConformalExitsAtTheBoundItself) {
  // 1 - 0.75 = 0.25 exactly.
  EXPECT_EQ(exit_index(Conformal{0.25}, {0.5f, 0.75f}), 1);
  EXPECT_EQ(exit_index(Conformal{0.125}, {0.5f, 0.75f}), std::nullopt);
}

// Worked by hand with alpha = 0.5 and scores 4, 4, 4:
//   M = 2, 3, 3.5;  V = 0.5*4 = 2, 0.5*2 + 0.5*1 = 1.5, 0.5*1.5 + 0.5*0.25 = 0.875.
// De-biased: 2/0.5 = 4, 1.5/0.75 = 2, 0.875/0.875 = 1.
TEST(Rules, EmaVarianceFollowsThePaper) {
  const std::vector<float> scores = {4, 4, 4};
  auto rule = [](double delta) {
    return EmaVariance{
        .alpha = 0.5, .delta = delta, .from_first = false, .debias = true, .warmup = 0};
  };
  EXPECT_EQ(exit_index(rule(4.5), scores), 0);
  EXPECT_EQ(exit_index(rule(4.0), scores), 1);  // Strictly below.
  EXPECT_EQ(exit_index(rule(2.0), scores), 2);
  EXPECT_EQ(exit_index(rule(1.0), scores), std::nullopt);
}

TEST(Rules, EmaVarianceWithoutDebias) {
  const EmaVariance rule{
      .alpha = 0.5, .delta = 1.0, .from_first = false, .debias = false, .warmup = 0};
  EXPECT_EQ(exit_index(rule, {4, 4, 4}), 2);
}

// As in the reference code. With alpha = 0.5 and scores 4, 8, 6, 6:
//   M = 4, 6, 6, 6;  V = 0, 0.5*4 = 2, 1, 0.5.
TEST(Rules, EmaVarianceFromTheFirstScoreWithAWarmup) {
  auto rule = [](double delta, std::int64_t warmup) {
    return EmaVariance{
        .alpha = 0.5, .delta = delta, .from_first = true, .debias = false, .warmup = warmup};
  };
  const std::vector<float> scores = {4, 8, 6, 6};
  EXPECT_EQ(exit_index(rule(1.5, 0), scores), 0);  // V_1 = 0: why the code needs a warm-up.
  EXPECT_EQ(exit_index(rule(1.5, 1), scores), 2);
  EXPECT_EQ(exit_index(rule(1.0, 1), scores), 3);
  EXPECT_EQ(exit_index(rule(100, 3), scores), 3);
  EXPECT_EQ(exit_index(rule(100, 4), scores), std::nullopt);
}

TEST(Rules, ResetForgetsTheTrace) {
  const std::vector<RuleParams> with_state = {
      EmaVariance{.alpha = 0.5, .delta = 2.0, .from_first = false, .debias = true, .warmup = 0},
      EmaVariance{.alpha = 0.5, .delta = 1.5, .from_first = true, .debias = false, .warmup = 1}};
  for (const RuleParams& params : with_state) {
    const auto rule = make_rule(params);
    const auto first = exit_index(*rule, std::vector<float>{4, 4, 4});
    ASSERT_TRUE(first);
    rule->reset();
    EXPECT_EQ(exit_index(*rule, std::vector<float>{4, 4, 4}), first);
  }
  const auto rule = make_rule(KIdentical{2});
  EXPECT_EQ(exit_index(*rule, Answers{{4}}), std::nullopt);
  rule->reset();
  EXPECT_EQ(exit_index(*rule, Answers{{4}, {4}}), 1);
}

TEST(Rules, SayTheirNameAndWhatTheyRead) {
  EXPECT_EQ(rule_name(Never{}), "never");
  EXPECT_EQ(rule_name(Budget{}), "budget");
  EXPECT_EQ(rule_name(KIdentical{}), "k_identical");
  EXPECT_EQ(rule_name(Threshold{}), "threshold");
  EXPECT_EQ(rule_name(EmaVariance{}), "ema_variance");
  EXPECT_EQ(rule_name(Conformal{}), "conformal");
  EXPECT_EQ(signal_type(Never{}), SignalType::kNone);
  EXPECT_EQ(signal_type(Budget{}), SignalType::kNone);
  EXPECT_EQ(signal_type(KIdentical{}), SignalType::kAnswer);
  EXPECT_EQ(signal_type(Threshold{}), SignalType::kScore);
  EXPECT_EQ(signal_type(EmaVariance{}), SignalType::kScore);
  EXPECT_EQ(signal_type(Conformal{}), SignalType::kScore);
}

TEST(Rules, RefuseParametersOutOfRange) {
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  auto ema = [](double alpha, double delta, std::int64_t warmup) {
    return EmaVariance{
        .alpha = alpha, .delta = delta, .from_first = false, .debias = true, .warmup = warmup};
  };
  EXPECT_NE(error_of(Budget{0}).find("tokens"), std::string::npos);
  EXPECT_NE(error_of(KIdentical{0}).find("k"), std::string::npos);
  EXPECT_NE(error_of(Threshold{kNan}).find("threshold"), std::string::npos);
  EXPECT_NE(error_of(Conformal{kNan}).find("max_nonconformity"), std::string::npos);
  EXPECT_NE(error_of(ema(0.0, 1, 0)).find("alpha"), std::string::npos);
  EXPECT_NE(error_of(ema(1.5, 1, 0)).find("alpha"), std::string::npos);
  EXPECT_NE(error_of(ema(kNan, 1, 0)).find("alpha"), std::string::npos);
  // 1 - alpha would round to 1, and the de-biased variance be 0 / 0.
  EXPECT_NE(error_of(ema(1e-17, 1, 0)).find("alpha"), std::string::npos);
  EXPECT_NE(error_of(ema(0.2, 0, 0)).find("delta"), std::string::npos);
  EXPECT_NE(error_of(ema(0.2, 1, -1)).find("warmup"), std::string::npos);
  EXPECT_EQ(error_of(ema(1.0, 1, 0)), "");
}

}  // namespace
