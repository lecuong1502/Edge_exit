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
