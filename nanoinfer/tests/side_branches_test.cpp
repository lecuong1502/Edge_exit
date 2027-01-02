// Side branches that decode (docs/SPEC.md §4.3), on a tiny random model (label "gpu"): part of T3.
#include "nanoinfer/runtime/side_branches.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "nanoinfer/kernels/philox.h"
#include "nanoinfer/model/device_weights.h"
#include "support/fake_model.h"
#include "support/fake_run_spec.h"

namespace {

using namespace nanoinfer::runtime;
using namespace nanoinfer::test_support;
using nanoinfer::io::BranchKind;
using nanoinfer::io::read_run_spec;
using nanoinfer::io::RunSpec;
using nanoinfer::model::CausalLm;
using nanoinfer::model::load_model;

class SideBranches : public ::testing::Test {
 protected:
  static constexpr int kPrompt = 7;

  void SetUp() override {
    spec_.eos_ids = {};  // Every branch runs to its limit, unless a test says otherwise.
    for (auto& [kind, branch] : spec_.side_branches) branch.sampling.max_new_tokens = 12;
  }

  // One branch per fork off a main sequence of 60 tokens, `batch` at a time.
  std::vector<Generation> branches(BranchKind kind, const std::vector<Fork>& forks, int batch,
                                   std::optional<std::uint64_t> seed = 11,
                                   const StopCondition& stop = {}) {
    KvCache cache(model_.config(),
                  {.capacity = 60, .branches = batch, .branch_capacity = kBranchTokens});
    const MainSequence main{
        .sequence = cache.main(0), .prompt_tokens = kPrompt, .query_id = 3, .seed = seed};
    for (int i = 0; i < 60; i += 10) {
      model_.forward(cache, main.sequence, std::span(ids_).subspan(i, 10), i);
    }
    return decode_side_branches(model_, cache, main, spec_, kind, forks, batch, stop);
  }

  // The same tokens as a main sequence of its own: no fork, one slot.
  Generation alone(BranchKind kind, const Fork& fork) {
    std::vector<std::int32_t> prompt(ids_.begin(), ids_.begin() + kPrompt + fork.position);
    const auto last = static_cast<std::uint32_t>(prompt.size() - 1);
    const auto& inserted = inserted_strings(spec_, kind)[fork.variant];
    prompt.insert(prompt.end(), inserted.begin(), inserted.end());
    KvCache cache(model_.config(), {.capacity = 100});
    const auto& branch = spec_.side_branches.at(kind);
    const DecodeOptions o{
        .sampling = sampling_params(branch.sampling),
        .seed = 11,
        .query_id = 3,
        .branch_id = nanoinfer::kernels::side_branch_id(branch.code, fork.variant, 0, last)};
    return decode(model_, cache, cache.main(0), prompt, spec_.eos_ids,
                  branch.sampling.max_new_tokens, o);
  }

  static std::vector<std::int32_t> tokens(int n) {
    std::vector<std::int32_t> out;
    for (int i = 0; i < n; ++i) out.push_back((i * 37 + 11) % 100);
    return out;
  }

  static constexpr int kBranchTokens = 20;
  RunSpec spec_ = read_run_spec(write_run_spec("side_branches_spec"));
  CausalLm model_{load_model(write_runnable_qwen2("side_branches")), 100};
  const std::vector<std::int32_t> ids_ = tokens(60);
};

// T3 for side branches: greedy and sampled tokens and logprobs are those of the same tokens in a
// sequence of their own, at every batch size.
TEST_F(SideBranches, GetTheTokensOfAnOrdinarySequenceAtEveryBatchSize) {
  const std::vector<Fork> forks = {{0, 0}, {1, 1}, {5, 0}, {20, 1}, {20, 0}, {52, 0}, {53, 1}};
  for (const BranchKind kind : {BranchKind::kExitAnswer, BranchKind::kProbe}) {
    for (const int batch : {1, 4, 7, 16}) {
      const auto got = branches(kind, forks, batch);
      ASSERT_EQ(got.size(), forks.size());
      for (std::size_t i = 0; i < forks.size(); ++i) {
        const Generation want = alone(kind, forks[i]);
        EXPECT_EQ(got[i].output_ids, want.output_ids) << i << " at batch " << batch;
        EXPECT_EQ(got[i].sampled_logprobs, want.sampled_logprobs) << i << " at batch " << batch;
      }
    }
  }
}

TEST_F(SideBranches, DrawFromTheirOwnStreams) {
  auto& probe = spec_.side_branches.at(BranchKind::kProbe);
  probe.sampling.temperature = 5.0;  // So that two streams surely give different tokens.
  const std::vector<Fork> fork = {{20, 0}};
  const auto got = branches(BranchKind::kProbe, fork, 1)[0].output_ids;
  EXPECT_EQ(branches(BranchKind::kProbe, fork, 1)[0].output_ids, got);
  EXPECT_NE(branches(BranchKind::kProbe, fork, 1, 12)[0].output_ids, got);
  probe.code = 9;
  EXPECT_NE(branches(BranchKind::kProbe, fork, 1)[0].output_ids, got);
}

TEST_F(SideBranches, StopAtTheirStopConditionWithoutChangingTheOthers) {
  const std::vector<Fork> forks = {{1, 0}, {20, 1}, {52, 0}};
  const auto whole = branches(BranchKind::kTrialAnswer, forks, 3);
  const std::int32_t last = whole[1].output_ids[4];
  const auto got = branches(BranchKind::kTrialAnswer, forks, 3, 11,
                            [&](std::span<const std::int32_t> ids) { return ids.back() == last; });
  for (std::size_t i = 0; i < forks.size(); ++i) {
    auto want = whole[i].output_ids;
    const auto at = std::ranges::find(want, last);
    const bool stopped = at != want.end();
    if (stopped) want.erase(at + 1, want.end());
    EXPECT_EQ(got[i].output_ids, want) << i;
    EXPECT_EQ(finish_reason_name(got[i].finish_reason), stopped ? "stopped" : "max_tokens") << i;
  }
  EXPECT_LE(got[1].output_ids.size(), 5u);
}

TEST_F(SideBranches, SizeTheCacheByTheInsertedStringAndTheTokenLimit) {
  EXPECT_EQ(branch_tokens(spec_, BranchKind::kExitAnswer, 1), 3 + 12);  // [5, 51, 52]
  EXPECT_EQ(branch_tokens(spec_, BranchKind::kLabelAnswer, 0), 2 + 12);
  EXPECT_EQ(branch_tokens(spec_, BranchKind::kTrialAnswer, 1), 1 + 12);  // [42]
  const auto none = static_cast<std::uint32_t>(spec_.probe_prompts.size());
  EXPECT_THROW(branch_tokens(spec_, BranchKind::kProbe, none), std::invalid_argument);
}

// 18 inserted tokens take two passes.
TEST_F(SideBranches, EntropiesAreThoseOfTheSameTokensInASequenceOfTheirOwn) {
  const std::vector<std::vector<std::int32_t>> strings = {{5, 50}, tokens(18)};
  const std::vector<Fork> forks = {{0, 1}, {20, 0}, {5, 1}, {20, 0}, {53, 1}};
  KvCache cache(model_.config(), {.capacity = 60, .branches = 1, .branch_capacity = 18});
  const MainSequence main{
      .sequence = cache.main(0), .prompt_tokens = kPrompt, .query_id = 3, .seed = std::nullopt};
  for (int i = 0; i < 60; i += 10) {
    model_.forward(cache, main.sequence, std::span(ids_).subspan(i, 10), i);
  }
  const auto got = side_branch_entropies(model_, cache, main, strings, forks, 0.6f);
  ASSERT_EQ(got.size(), forks.size());
  for (std::size_t i = 0; i < forks.size(); ++i) {
    std::vector<std::int32_t> ids(ids_.begin(), ids_.begin() + kPrompt + forks[i].position);
    const auto& inserted = strings[forks[i].variant];
    ids.insert(ids.end(), inserted.begin(), inserted.end());
    KvCache own(model_.config(), {.capacity = 100, .branches = 1, .branch_capacity = 1});
    const auto prefix = std::span(ids).first(ids.size() - 1);
    for (std::size_t t = 0; t < prefix.size(); ++t) {
      model_.forward(own, own.main(0), prefix.subspan(t, 1), static_cast<int>(t));
    }
    const MainSequence whole{.sequence = own.main(0),
                             .prompt_tokens = static_cast<std::int64_t>(prefix.size()),
                             .query_id = 3,
                             .seed = std::nullopt};
    const std::vector<std::vector<std::int32_t>> last = {{ids.back()}};
    const auto want =
        side_branch_entropies(model_, own, whole, last, std::vector<Fork>{{0, 0}}, 0.6f);
    EXPECT_EQ(got[i], want[0]) << i;  // The same bits.
  }
  EXPECT_THROW(side_branch_entropies(model_, cache, main, strings, std::vector<Fork>{{3, 2}}, 0.6f),
               std::invalid_argument);
  EXPECT_THROW(
      side_branch_entropies(model_, cache, main, strings, std::vector<Fork>{{54, 0}}, 0.6f),
      std::invalid_argument);
}

TEST_F(SideBranches, RefusesForksItCannotRun) {
  EXPECT_THROW(branches(BranchKind::kProbe, {{54, 0}}, 1), std::invalid_argument);
  const auto none = static_cast<std::uint32_t>(spec_.probe_prompts.size());
  EXPECT_THROW(branches(BranchKind::kProbe, {{3, none}}, 1), std::invalid_argument);
  EXPECT_THROW(branches(BranchKind::kProbe, {{3, 0}}, 1, std::nullopt), std::runtime_error);
  EXPECT_NO_THROW(branches(BranchKind::kExitAnswer, {{3, 0}}, 1, std::nullopt));  // Greedy.
}

}  // namespace
