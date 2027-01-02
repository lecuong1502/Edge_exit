#include "nanoinfer/io/run_spec.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "support/fake_run_spec.h"
#include "support/safetensors_builder.h"

namespace {

using nanoinfer::io::read_run_spec;
using nanoinfer::io::RunSpec;
using nanoinfer::io::RunSpecError;
using nanoinfer::test_support::FakeRunSpec;
using nanoinfer::test_support::write_file;
using nanoinfer::test_support::write_run_spec;

// The message of the RunSpecError that reading `dir` throws, or "" if it does not throw.
std::string error_of(const std::filesystem::path& dir) {
  try {
    (void)read_run_spec(dir);
  } catch (const RunSpecError& e) {
    return e.what();
  }
  return "";
}

#define EXPECT_ERROR(dir, text) \
  EXPECT_NE(error_of(dir).find(text), std::string::npos) << error_of(dir)

TEST(RunSpec, ReadsWhatTheEngineNeeds) {
  const RunSpec s = read_run_spec(write_run_spec("rs_ok"));
  EXPECT_EQ(s.model_id, "test/tiny");
  EXPECT_EQ(s.model_revision, "abc123");
  EXPECT_EQ(s.vocab_size, 100);
  EXPECT_EQ(s.eos_ids, (std::vector<std::int32_t>{7, 9}));
  EXPECT_EQ(s.main_sampling.temperature, 0.6);
  EXPECT_EQ(s.main_sampling.top_p, 0.95);
  EXPECT_EQ(s.main_sampling.top_k, 20);
  EXPECT_EQ(s.main_sampling.max_new_tokens, 64);
  ASSERT_EQ(s.queries.size(), 2u);
  EXPECT_EQ(s.queries[0].query_id, 0u);
  EXPECT_EQ(s.queries[0].prompt_ids, (std::vector<std::int32_t>{1, 2, 3}));
  EXPECT_EQ(s.queries[1].query_id, 4u);
  EXPECT_EQ(s.queries[1].prompt_ids, (std::vector<std::int32_t>{99}));
}

// What a trace manifest records about its run spec (docs/SPEC.md §6.1), and what the engine needs
// to find the end of thinking in an output (§6.3).
TEST(RunSpec, ReadsTheBenchmarkTheThinkEndSpellingsAndTheManifestsHash) {
  const auto dir = write_run_spec("rs_trace");
  const RunSpec s = read_run_spec(dir);
  EXPECT_EQ(s.benchmark, "bench");
  EXPECT_EQ(s.split, "test");
  EXPECT_EQ(s.think_end_ids, (std::vector<std::vector<std::int32_t>>{{5}, {8, 6}}));
  EXPECT_EQ(s.manifest_sha256, nanoinfer::io::sha256_file_hex(dir / "manifest.json"));

  FakeRunSpec f;
  f.think_end_ids = "[[5], []]";
  EXPECT_ERROR(write_run_spec("rs_think_empty", f), "think_end_ids");
  f.think_end_ids = "[[5], [100]]";
  EXPECT_ERROR(write_run_spec("rs_think_vocab", f), "think_end_ids");
}

// What the signal pass and exit answers need (docs/SPEC.md §6.2, §6.4).
TEST(RunSpec, ReadsTheCheckpointTokensAndTheSideBranches) {
  using nanoinfer::io::BranchKind;
  using Spellings = std::vector<std::vector<std::int32_t>>;
  const RunSpec s = read_run_spec(write_run_spec("rs_branches"));
  EXPECT_EQ(s.step_boundary_ids, (std::vector<std::int32_t>{20, 21}));
  EXPECT_EQ(s.cue_sets.at("deer"), (Spellings{{30}, {31}}));
  EXPECT_EQ(s.cue_sets.at("lynx"), (Spellings{{32}, {33, 34}, {30}, {31}}));
  EXPECT_EQ(s.probe_prompts,
            (Spellings{{40, 41}, {42}, {43, 44}, {48, 5, 49}, {60, 61, 62}, {63}}));
  EXPECT_EQ(s.probe_prompt_names, (std::vector<std::string>{"a", "b", "dynasor.probe", "eat.prefix",
                                                            "deer.inducer", "deer.inducer_gpqa"}));
  EXPECT_EQ(s.exit_suffixes, (Spellings{{5, 50}, {5, 51, 52}}));
  EXPECT_EQ(s.side_branches.at(BranchKind::kTrialAnswer).code, 1u);
  EXPECT_EQ(s.side_branches.at(BranchKind::kProbe).code, 2u);
  EXPECT_EQ(s.side_branches.at(BranchKind::kProbe).sampling.temperature, 0.6);
  EXPECT_EQ(s.side_branches.at(BranchKind::kExitAnswer).code, 3u);
  EXPECT_EQ(s.side_branches.at(BranchKind::kExitAnswer).sampling.max_new_tokens, 6);
  EXPECT_EQ(s.side_branches.at(BranchKind::kLabelAnswer).sampling.max_new_tokens, 3);
}

TEST(RunSpec, RefusesBranchFieldsThatDisagree) {
  auto with = [](const std::string& from, const std::string& to) {
    FakeRunSpec f;
    f.branches.replace(f.branches.find(from), from.size(), to);
    return write_run_spec("rs_bad_branches", f);
  };
  EXPECT_ERROR(with(R"("deer": ["Wait"])", R"("deer": ["Hold"])"), "Hold");
  EXPECT_ERROR(
      with(R"({"variant": 1, "name": "b", "ids": [42]})", R"({"variant": 2, "ids": [42]})"),
      "variant");
  EXPECT_ERROR(with("[5, 50]", "[5, 100]"), "exit_suffixes");
  EXPECT_ERROR(with(R"("probe": 2)", R"("probe": 128)"), "branch_kind_codes");
}

TEST(RunSpec, ReadsTheBraceTokensIfThereAreAny) {
  const RunSpec s = read_run_spec(write_run_spec("rs_braces"));
  ASSERT_TRUE(s.brace_tokens);
  EXPECT_EQ(s.brace_tokens->size(), 3u);
  EXPECT_EQ(s.brace_tokens->at(46).net, 1);
  EXPECT_EQ(s.brace_tokens->at(47).low, -1);
  EXPECT_EQ(s.brace_tokens->at(47).keep, 47);
  EXPECT_EQ(s.brace_tokens->at(45).keep, std::nullopt);
  FakeRunSpec f;
  const std::string name = "\"brace_tokens\"";
  f.branches.replace(f.branches.find(name), name.size(), "\"unknown\"");
  EXPECT_FALSE(read_run_spec(write_run_spec("rs_no_braces", f)).brace_tokens);
  f = {};
  f.branches.replace(f.branches.find("[45, -1"), 7, "[45, 1");
  EXPECT_ERROR(write_run_spec("rs_bad_brace", f), "brace_tokens");
}

TEST(RunSpec, ReadsTheStopStringsIfThereAreAny) {
  const RunSpec s = read_run_spec(write_run_spec("rs_stops"));
  const auto& stop = s.stop_strings.at("deer.trial_answer");
  EXPECT_EQ(stop.states, 2);
  EXPECT_EQ(stop.next.size(), 3u);
  EXPECT_EQ(stop.next.at(46), (std::vector<std::int32_t>{0, -1}));
  auto with = [](const std::string& from, const std::string& to) {
    FakeRunSpec f;
    f.branches.replace(f.branches.find(from), from.size(), to);
    return write_run_spec("rs_other_stops", f);
  };
  EXPECT_TRUE(read_run_spec(with("stop_strings", "unknown")).stop_strings.empty());
  EXPECT_ERROR(with("[46, 0, -1]", "[46, 0]"), "stop_strings");      // A state without a next one.
  EXPECT_ERROR(with("[46, 0, -1]", "[46, 2, -1]"), "stop_strings");  // No such state.
  EXPECT_ERROR(with("[46, 0, -1]", "[100, 0, -1]"), "stop_strings");
}

TEST(RunSpec, ATraceFitsAnotherRunSpecWithTheSameMainRun) {
  const RunSpec made = read_run_spec(write_run_spec("rs_made"));
  RunSpec other = made;
  other.manifest_sha256 = "another";
  other.brace_tokens.reset();
  other.stop_strings.clear();
  other.exit_suffixes.push_back({1});
  EXPECT_NO_THROW(require_same_traces(made, other));
  const auto refused = [&](auto change) {
    RunSpec changed = made;
    change(changed);
    try {
      require_same_traces(made, changed);
    } catch (const RunSpecError& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  const auto has = [](const std::string& s, const char* part) {
    return s.find(part) != std::string::npos;
  };
  EXPECT_TRUE(has(refused([](RunSpec& s) { s.model_revision = "x"; }), "another model"));
  EXPECT_TRUE(has(refused([](RunSpec& s) { s.split = "dev"; }), "split"));
  EXPECT_TRUE(has(refused([](RunSpec& s) { s.think_end_ids.pop_back(); }), "</think>"));
  EXPECT_TRUE(has(refused([](RunSpec& s) { s.main_sampling.top_k = 1; }), "sampling"));
  EXPECT_TRUE(has(refused([](RunSpec& s) { s.queries[1].prompt_ids[0] = 1; }), "prompts"));
}

TEST(RunSpec, RefusesAManifestOfAnotherKindOrVersion) {
  FakeRunSpec f;
  f.kind = "traces";
  EXPECT_ERROR(write_run_spec("rs_kind", f), "traces");
  f = {};
  f.schema_version = 2;
  EXPECT_ERROR(write_run_spec("rs_version", f), "schema_version");
}

TEST(RunSpec, RefusesAMissingOrChangedFile) {
  auto dir = write_run_spec("rs_changed");
  write_file(dir / "queries.jsonl", FakeRunSpec{}.queries + "\n");
  EXPECT_ERROR(dir, "queries.jsonl");
  std::filesystem::remove(dir / "queries.jsonl");
  EXPECT_ERROR(dir, "queries.jsonl");
  std::filesystem::remove(dir / "manifest.json");
  EXPECT_ERROR(dir, "manifest.json");
}

TEST(RunSpec, RefusesAFileTheManifestDoesNotCover) {
  FakeRunSpec f;
  f.list_queries = false;
  EXPECT_ERROR(write_run_spec("rs_unlisted", f), "queries.jsonl");
}

TEST(RunSpec, RefusesContentsThatDisagree) {
  FakeRunSpec f;
  f.manifest_revision = "other";
  EXPECT_ERROR(write_run_spec("rs_revision", f), "revision");
  f = {};
  f.query_count = 3;
  EXPECT_ERROR(write_run_spec("rs_count", f), "query_count");
  f = {};
  f.eos_id = 100;
  EXPECT_ERROR(write_run_spec("rs_eos", f), "runspec.json: $.eos_ids[1]");
  f = {};
  f.queries = "{\"query_id\": 4, \"prompt_ids\": [1]}\n{\"query_id\": 4, \"prompt_ids\": [1]}\n";
  EXPECT_ERROR(write_run_spec("rs_twice", f), "query_id 4");
}

TEST(RunSpec, RefusesSamplingSettingsOutsideTheirRange) {
  for (const auto& [temperature, top_p, top_k] :
       {std::tuple{-0.1, 0.9, 0}, std::tuple{0.6, 0.0, 0}, std::tuple{0.6, 1.5, 0},
        std::tuple{0.6, 0.9, -1}}) {
    FakeRunSpec f;
    f.temperature = temperature;
    f.top_p = top_p;
    f.top_k = top_k;
    EXPECT_THROW(read_run_spec(write_run_spec("rs_sampling", f)), RunSpecError)
        << temperature << " " << top_p << " " << top_k;
  }
}

TEST(RunSpec, RefusesPromptsTheModelCannotRun) {
  FakeRunSpec f;
  f.queries = "{\"query_id\": 0, \"prompt_ids\": [1]}\n{\"query_id\": 1, \"prompt_ids\": [100]}\n";
  EXPECT_ERROR(write_run_spec("rs_vocab", f), "queries.jsonl:2");
  f.queries = "{\"query_id\": 0, \"prompt_ids\": [1]}\n{\"query_id\": 1, \"prompt_ids\": []}\n";
  EXPECT_ERROR(write_run_spec("rs_empty", f), "queries.jsonl:2");
  f.queries =
      "{\"query_id\": 0, \"prompt_ids\": [1]}\n{\"query_id\": 4294967296, \"prompt_ids\": [1]}\n";
  EXPECT_ERROR(write_run_spec("rs_u32", f), "queries.jsonl:2");
}

}  // namespace
