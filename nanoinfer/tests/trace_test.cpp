// Trace records, logit hash records, and traces manifests (docs/SPEC.md §6.1, §6.3): the CUDA-free
// part, built and tested by CI.
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <string>
#include <vector>

#include "nanoinfer/commit.h"
#include "nanoinfer/io/manifest.h"
#include "nanoinfer/io/sha256.h"
#include "nanoinfer/io/trace.h"
#include "support/fake_model.h"

namespace {

namespace fs = std::filesystem;
using namespace nanoinfer::io;
using namespace nanoinfer::test_support;

const fs::path kFixture = fs::path(EDGEEXIT_TEST_DATA_DIR) / "traces";

std::string read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

TEST(ThinkEndPos, IsWhereTheFirstSpellingOfThinkEndStarts) {
  const std::vector<std::vector<std::int32_t>> one = {{5}};
  EXPECT_EQ(think_end_pos(std::vector<std::int32_t>{1, 2, 5, 3, 5}, one), 2);
  EXPECT_EQ(think_end_pos(std::vector<std::int32_t>{5}, one), 0);
  EXPECT_EQ(think_end_pos(std::vector<std::int32_t>{1, 2, 3}, one), std::nullopt);
  EXPECT_EQ(think_end_pos(std::vector<std::int32_t>{}, one), std::nullopt);

  // A plain-text </think> has several spellings; whichever starts first wins.
  const std::vector<std::vector<std::int32_t>> many = {{8, 6, 4}, {6, 4}};
  EXPECT_EQ(think_end_pos(std::vector<std::int32_t>{1, 8, 6, 4}, many), 1);
  EXPECT_EQ(think_end_pos(std::vector<std::int32_t>{1, 7, 6, 4}, many), 2);
  EXPECT_EQ(think_end_pos(std::vector<std::int32_t>{1, 8, 6}, many), std::nullopt);  // Cut off.
}

// docs/SPEC.md §6.4: `</think>` is not complete within the first p tokens, and one follows them.
TEST(LastExitPos, IsTheLastPositionBeforeThinkEndIsCompleteOrTheOutputEnds) {
  using Ids = std::vector<std::int32_t>;
  const std::vector<Ids> one = {{5}}, many = {{8, 6, 4}, {6, 4}, {2, 5, 5}, {5}};
  EXPECT_EQ(last_exit_pos(Ids{1, 2, 5, 3, 5}, one), 2);  // Its think_end_pos.
  EXPECT_EQ(last_exit_pos(Ids{5, 1}, one), 0);
  EXPECT_EQ(last_exit_pos(Ids{1, 2, 3}, one), 2);
  EXPECT_EQ(last_exit_pos(Ids{1, 2, 5}, one), 2);
  EXPECT_EQ(last_exit_pos(Ids{1}, one), 0);
  EXPECT_EQ(last_exit_pos(Ids{1, 8, 6, 4, 9}, many), 3);  // Complete after four tokens.
  EXPECT_EQ(last_exit_pos(Ids{1, 8, 6}, many), 2);        // Cut off.
  EXPECT_EQ(last_exit_pos(Ids{2, 5, 5, 9}, many), 1);     // The spelling that is complete first.
  EXPECT_THROW(last_exit_pos(Ids{}, one), std::invalid_argument);
}

// The committed fixture is the contract with edgeexit/manifest.py (tests/test_cpp_traces.py).
// Its values are made up.
TracesManifest fixture_manifest() {
  return {.nanoinfer_commit = "0123456789abcdef0123456789abcdef01234567",
          .model_id = "test/tiny",
          .model_revision = "abc123",
          .precision = "bf16",
          .lm_head_dtype = "bf16",
          .checkpoint_sha256 = {{"model.safetensors", std::string(64, 'd')}},
          .benchmark = "bench",
          .split = "test",
          .seed = 7,
          .sampling = {.temperature = 0.6, .top_p = 0.95, .top_k = 20, .max_new_tokens = 64},
          .device = {.name = "NVIDIA GeForce RTX 4050 Laptop GPU",
                     .driver = "580.196.07",
                     .cuda = "12.9",
                     .sm_count = 20},
          .inputs = {{.kind = "runspec",
                      .path = "data/runspecs/tiny/bench",
                      .manifest_sha256 = std::string(64, 'e')}}};
}

TEST(TraceJson, WritesTheRecordsOfTheSharedFixture) {
  const TraceRecord sampled{.query_id = 0,
                            .seed = 7,
                            .output_ids = {11, 5, 12, 7},
                            .sampled_logprobs = {-0.25f, -1.5f, -0.125f, -3.0f},
                            .finish_reason = "eos",
                            .think_end_pos = 1};
  const TraceRecord cut{.query_id = 4,
                        .seed = 7,
                        .output_ids = {13, 14},
                        .sampled_logprobs = {-0.5f, -2.0f},
                        .finish_reason = "max_tokens",
                        .think_end_pos = std::nullopt};
  EXPECT_EQ(trace_json(sampled) + "\n" + trace_json(cut) + "\n", read(kFixture / "traces.jsonl"));
  const std::vector<std::uint64_t> h0 = {0x0123456789abcdefu, 1, 2, 0xffffffffffffffffu};
  const std::vector<std::uint64_t> h1 = {3, 4};
  EXPECT_EQ(logit_hashes_json(0, 7, h0) + "\n" + logit_hashes_json(4, 7, h1) + "\n",
            read(kFixture / "logit_hashes.jsonl"));
  TraceRecord empty;
  empty.query_id = 1;
  empty.finish_reason = "eos";
  EXPECT_EQ(trace_json(empty), R"({"query_id":1,"seed":null,"output_ids":[],"sampled_logprobs":[],)"
                               R"("finish_reason":"eos","think_end_pos":null})");
}

TEST(ManifestJson, WritesTheManifestOfTheSharedFixture) {
  const std::map<std::string, std::string> files = {
      {"logit_hashes.jsonl", sha256_file_hex(kFixture / "logit_hashes.jsonl")},
      {"traces.jsonl", sha256_file_hex(kFixture / "traces.jsonl")}};
  EXPECT_EQ(manifest_json(fixture_manifest(), "2026-12-20T05:01:02Z", files),
            read(kFixture / "manifest.json"));
}

TEST(ReadTraces, ReadsBackTheSharedFixture) {
  const TraceSet set = read_traces(kFixture);
  const std::map<std::string, std::string> files = {
      {"logit_hashes.jsonl", sha256_file_hex(kFixture / "logit_hashes.jsonl")},
      {"traces.jsonl", sha256_file_hex(kFixture / "traces.jsonl")}};
  EXPECT_EQ(manifest_json(set.manifest, "2026-12-20T05:01:02Z", files),
            read(kFixture / "manifest.json"));
  EXPECT_EQ(set.manifest_sha256, sha256_file_hex(kFixture / "manifest.json"));
  std::string text;
  for (const TraceRecord& t : set.traces) text += trace_json(t) + "\n";
  EXPECT_EQ(text, read(kFixture / "traces.jsonl"));
}

TEST(ReadTraces, RefusesTracesThatAreNotWhatTheManifestSays) {
  const auto error = [](const std::string& records, const std::string& listed) {
    const fs::path dir = fresh_dir("read_traces");
    write_file(dir / "traces.jsonl", listed);
    write_manifest(dir, fixture_manifest(), std::vector<std::string>{"traces.jsonl"});
    write_file(dir / "traces.jsonl", records);
    try {
      read_traces(dir);
    } catch (const std::runtime_error& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  const auto record = [](int query, int seed, const std::string& ids) {
    return R"({"query_id":)" + std::to_string(query) + R"(,"seed":)" + std::to_string(seed) +
           R"(,"output_ids":)" + ids +
           R"(,"sampled_logprobs":[],"finish_reason":"eos","think_end_pos":null})" + "\n";
  };
  const auto refusal = [&](const std::string& records) { return error(records, records); };
  EXPECT_EQ(refusal(record(1, 7, "[3]")), "");
  EXPECT_NE(error(record(1, 7, "[3]"), "{}\n").find("SHA-256"), std::string::npos);
  EXPECT_NE(refusal(record(1, 8, "[3]")).find("traces.jsonl:1: the manifest has another seed"),
            std::string::npos);
  EXPECT_NE(refusal(record(1, 7, "[3]") + record(1, 7, "[4]")).find(":2: the query appears twice"),
            std::string::npos);
  EXPECT_NE(refusal(record(1, 7, "[]")).find("without tokens"), std::string::npos);
  EXPECT_NE(refusal(record(1, 7, "[-1]")).find("not a token ID"), std::string::npos);
}

// The signals fixture is what replay reads (tests/replay_test.cpp), and tests/test_cpp_answers.py
// reads the answers fixture.
TEST(ManifestJson, WritesTheManifestsOfTheSignalsAndAnswersFixtures) {
  const fs::path data = EDGEEXIT_TEST_DATA_DIR;
  const auto digests = [](const fs::path& dir, const std::vector<std::string>& names) {
    std::map<std::string, std::string> out;
    for (const std::string& name : names) out[name] = sha256_file_hex(dir / name);
    return out;
  };
  TracesManifest m = fixture_manifest();
  m.inputs = {{.kind = "traces",
               .path = "data/traces/tiny/bench/bf16/seed7",
               .manifest_sha256 = std::string(64, 'a')}};
  const std::vector<std::string> extractors = {"dynasor@1", "eat@1", "rom@1"};
  EXPECT_EQ(signals_manifest_json(
                m, extractors, "2026-12-20T05:01:02Z",
                digests(data / "signals", {"signals/dynasor@1.jsonl", "signals/eat@1.jsonl",
                                           "signals/rom@1.jsonl", "trace_index.jsonl"})),
            read(data / "signals" / "manifest.json"));
  m.sampling = {.temperature = 0.0, .top_p = 1.0, .top_k = 0, .max_new_tokens = 512};
  EXPECT_EQ(answers_manifest_json(m, "2026-12-20T05:01:02Z",
                                  digests(data / "answers", {"answers.jsonl"})),
            read(data / "answers" / "manifest.json"));
}

// OutputDir resumes a run only if its manifest text, but for created_at and the file hashes, is
// the same; every field that changes traces must therefore change the text.
TEST(ManifestJson, ChangesWithEveryFieldThatChangesTraces) {
  const std::map<std::string, std::string> files = {{"traces.jsonl", ""}};
  const auto text = [&](const TracesManifest& m) { return manifest_json(m, "t", files); };
  const std::string base = text(fixture_manifest());
  std::vector<TracesManifest> changed(6, fixture_manifest());
  changed[0].nanoinfer_commit += "-dirty";
  changed[1].checkpoint_sha256["model.safetensors"][0] = 'c';
  changed[2].seed = std::nullopt;
  changed[3].sampling.max_new_tokens = 65;
  changed[4].device.name = "another GPU";
  changed[5].inputs[0].manifest_sha256[0] = 'f';
  for (std::size_t i = 0; i < changed.size(); ++i) {
    EXPECT_NE(text(changed[i]), base) << i;
  }
  EXPECT_EQ(text(fixture_manifest()), base);
}

TEST(WriteManifest, HashesTheFilesAndRefusesToOverwrite) {
  const fs::path dir = fs::temp_directory_path() / "nanoinfer_write_manifest";
  fs::remove_all(dir);
  fs::create_directories(dir);
  std::ofstream(dir / "traces.jsonl") << "{}\n";
  const std::vector<std::string> files = {"traces.jsonl"};
  write_manifest(dir, fixture_manifest(), files);
  const std::string text = read(dir / "manifest.json");
  EXPECT_NE(text.find(sha256_file_hex(dir / "traces.jsonl")), std::string::npos) << text;
  EXPECT_THROW(write_manifest(dir, fixture_manifest(), files), std::runtime_error);
}

// The manifest that `python -m edgeexit.quant build` writes beside a quantized model.
TEST(QuantizedModelManifest, GivesTheModelAndRefusesOneThatDoesNotMatchItsFiles) {
  const QuantizedPair pair = write_quantized_pair("quantized_manifest", "w4-awq");
  const fs::path manifest = pair.quantized / "manifest.json";
  const QuantizedModel q = read_quantized_model(pair.quantized);
  EXPECT_EQ(q.model_id, "test/tiny");
  EXPECT_EQ(q.model_revision, "abc123");
  EXPECT_EQ(q.precision, "w4-awq");
  EXPECT_EQ(q.checkpoint_sha256.at("model.safetensors"),
            sha256_file_hex(pair.quantized / "model.safetensors"));
  EXPECT_EQ(q.manifest_sha256, sha256_file_hex(manifest));

  auto expect_refused = [&](const std::string& needle) {
    try {
      (void)read_quantized_model(pair.quantized);
      FAIL() << "expected an error containing " << needle;
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
    }
  };
  const std::string good = read(manifest);
  auto with = [&](const std::string& from, const std::string& to) {
    std::string s = good;
    s.replace(s.find(from), from.size(), to);
    write_file(manifest, s);
  };
  with("quantized_model", "traces");
  expect_refused("quantized_model");
  with("\"schema_version\": 1", "\"schema_version\": 2");
  expect_refused("schema_version 2");
  with("\"config.json\"", "\"other.json\"");
  expect_refused("config.json");
  with(q.checkpoint_sha256.at("model.safetensors"), std::string(64, '0'));
  expect_refused("disagree on model.safetensors");
  write_file(manifest, good);
  const std::string config = read(pair.quantized / "config.json");
  write_file(pair.quantized / "config.json", config + " ");
  expect_refused("SHA-256 of config.json");
  write_file(pair.quantized / "config.json", config);
  EXPECT_NO_THROW((void)read_quantized_model(pair.quantized));
  fs::remove(pair.quantized / "model.safetensors");
  expect_refused("model.safetensors is missing");
  fs::remove(manifest);
  expect_refused("missing");
}

TEST(UtcTimestamp, WritesWholeSecondsInUtc) {
  using namespace std::chrono;
  EXPECT_EQ(utc_timestamp(system_clock::time_point(seconds(0))), "1970-01-01T00:00:00Z");
  EXPECT_EQ(utc_timestamp(system_clock::time_point(seconds(1797742862) + milliseconds(999))),
            "2026-12-20T05:01:02Z");
}

TEST(NanoinferCommit, IsAGitCommitOrUnknown) {
  const std::string commit(nanoinfer::nanoinfer_commit());
  EXPECT_TRUE(std::regex_match(commit, std::regex("[0-9a-f]{40}(-dirty)?|unknown"))) << commit;
}

}  // namespace
