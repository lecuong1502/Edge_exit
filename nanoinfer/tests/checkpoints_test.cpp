// Where checkpoints go in a trace (docs/SPEC.md §6.4): CUDA-free, built and tested by CI.
#include "nanoinfer/signals/checkpoints.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/io/run_spec.h"

namespace {

using nanoinfer::io::RunSpec;
using nanoinfer::signals::Checkpoint;
using nanoinfer::signals::kind_name;
using nanoinfer::signals::parse_checkpoint_rule;
using nanoinfer::signals::place_checkpoints;

using Ids = std::vector<std::int32_t>;
using Checkpoints = std::vector<Checkpoint>;

RunSpec spec() {
  RunSpec s;
  s.step_boundary_ids = {20, 21};
  s.cue_sets["deer"] = {{30}, {31}};
  s.cue_sets["lynx"] = {{32}, {33, 34}, {34}, {30}};
  return s;
}

Checkpoints place(const std::string& rule, const Ids& ids, std::int64_t last_exit_pos) {
  return place_checkpoints(parse_checkpoint_rule(rule), spec(), ids, last_exit_pos);
}

TEST(Checkpoints, AStepEndsAfterEachBoundaryToken) {
  const Ids ids = {20, 1, 21, 20, 2, 20};
  EXPECT_EQ(place("step", ids, 5), (Checkpoints{{1, 1}, {3, 3}, {4, 4}}));
  EXPECT_EQ(place("step", ids, 3), (Checkpoints{{1, 1}, {3, 3}}));  // One at the last exit.
  EXPECT_EQ(place("step", {1, 2, 3}, 2), Checkpoints{});
}

TEST(Checkpoints, ACueCheckpointStandsBeforeTheCue) {
  EXPECT_EQ(place("cue:deer", {30, 1, 31, 30, 2, 30}, 4), (Checkpoints{{0, 0}, {2, 2}, {3, 3}}));
  // Two cues that start at one place, or a cue inside another, give one checkpoint per place.
  EXPECT_EQ(place("cue:lynx", {1, 33, 34, 2}, 3), (Checkpoints{{1, 1}, {2, 2}}));
  EXPECT_EQ(place("cue:lynx", {1, 2, 33}, 2), Checkpoints{});  // The cue is cut off.
}

TEST(Checkpoints, ALimitKeepsTheFirstOnes) {
  auto rule = parse_checkpoint_rule("cue:deer");
  const Ids ids = {30, 1, 31, 30, 2, 30};
  rule.limit = 2;
  EXPECT_EQ(place_checkpoints(rule, spec(), ids, 4), (Checkpoints{{0, 0}, {2, 2}}));
  rule.limit = 9;
  EXPECT_EQ(place_checkpoints(rule, spec(), ids, 4), (Checkpoints{{0, 0}, {2, 2}, {3, 3}}));
  rule.limit = 0;
  EXPECT_THROW(place_checkpoints(rule, spec(), ids, 4), std::invalid_argument);
}

TEST(Checkpoints, AnAfterCueCheckpointExitsBeforeTheCue) {
  EXPECT_EQ(place("after_cue:deer", {30, 1, 31, 2}, 3), (Checkpoints{{1, 0}, {3, 2}}));
  EXPECT_EQ(place("after_cue:lynx", {1, 33, 34, 2}, 3), (Checkpoints{{3, 1}}));  // The longest.
  EXPECT_EQ(place("after_cue:deer", {1, 30, 5}, 1), Checkpoints{});
}

TEST(Checkpoints, EveryNAndEveryTokenCountFromTheFirstToken) {
  const Ids ids(10, 1);
  EXPECT_EQ(place("every_n:3", ids, 9), (Checkpoints{{3, 3}, {6, 6}, {9, 9}}));
  EXPECT_EQ(place("every_n:3", ids, 8), (Checkpoints{{3, 3}, {6, 6}}));
  EXPECT_EQ(place("every_token", ids, 3), (Checkpoints{{1, 1}, {2, 2}, {3, 3}}));
  EXPECT_EQ(place("every_token", ids, 0), Checkpoints{});
}

TEST(Checkpoints, RefusesARuleItCannotPlace) {
  for (const char* text : {"", "steps", "every_n", "every_n:", "every_n:0", "every_n:-4",
                           "every_n:3x", "every_n:99999999999999999999", "cue", "cue:", "step:2"}) {
    EXPECT_THROW(parse_checkpoint_rule(text), std::invalid_argument) << text;
  }
  EXPECT_THROW(place("cue:rom", {1}, 0), std::invalid_argument);
}

TEST(Checkpoints, NamesEachKindAsSignalFilesDo) {
  EXPECT_EQ(kind_name(parse_checkpoint_rule("step").kind), "step");
  EXPECT_EQ(kind_name(parse_checkpoint_rule("every_n:64").kind), "every_n");
  EXPECT_EQ(kind_name(parse_checkpoint_rule("every_token").kind), "every_token");
  EXPECT_EQ(kind_name(parse_checkpoint_rule("after_cue:deer").kind), "cue");
}

}  // namespace
