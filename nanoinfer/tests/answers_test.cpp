// Requests for exit answers, and the directory that caches the answers (docs/SPEC.md §5, §6.6):
// CUDA-free, built and tested by CI.
#include "nanoinfer/io/answers.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"
#include "support/safetensors_builder.h"

namespace {

namespace fs = std::filesystem;
using namespace nanoinfer::io;
using nanoinfer::test_support::fresh_dir;
using nanoinfer::test_support::write_file;

std::string read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

ManifestText manifest(std::int64_t max_new_tokens = 512) {
  TracesManifest m;
  m.sampling.max_new_tokens = max_new_tokens;
  return [m](std::string_view created_at, const std::map<std::string, std::string>& files) {
    return answers_manifest_json(m, created_at, files);
  };
}

AnswerRecord answer(std::uint32_t query, std::int64_t position, std::uint32_t suffix = 0) {
  return {.key = {.query_id = query, .position = position, .exit_suffix_id = suffix},
          .seed = 7,
          .output_ids = {static_cast<std::int32_t>(query), 5},
          .finish_reason = "eos"};
}

std::string text(const std::vector<AnswerRecord>& records) {
  std::string out;
  for (const AnswerRecord& r : records) out += answer_json(r) + "\n";
  return out;
}

std::string error_of(const fs::path& dir, const ManifestText& m) {
  try {
    AnswerCache(dir, m);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

TEST(AnswerJson, WritesTheRecordsOfTheSharedFixture) {
  const AnswerRecord a{
      .key = {0, 10, 0}, .seed = 7, .output_ids = {21, 22, 7}, .finish_reason = "eos"};
  const AnswerRecord b{
      .key = {0, 10, 1}, .seed = 7, .output_ids = {23, 24}, .finish_reason = "max_tokens"};
  const AnswerRecord c{.key = {4, 0, 0}, .seed = 7, .output_ids = {7}, .finish_reason = "eos"};
  EXPECT_EQ(text({a, b, c}), read(fs::path(EDGEEXIT_TEST_DATA_DIR) / "answers" / "answers.jsonl"));
}

TEST(AnswerRequests, GivesEachDistinctKeyOnceInOrder) {
  const fs::path path = fresh_dir("answer_requests") / "requests.jsonl";
  write_file(path, R"({"query_id":4,"position":9,"exit_suffix_id":1})"
                   "\n"
                   R"({"query_id":0,"position":12,"exit_suffix_id":0})"
                   "\n"
                   R"({"query_id":4,"position":9,"exit_suffix_id":1})"
                   "\n"
                   R"({"query_id":4,"position":9,"exit_suffix_id":0})"
                   "\n");
  EXPECT_EQ(read_answer_requests(path), (std::vector<AnswerKey>{{0, 12, 0}, {4, 9, 0}, {4, 9, 1}}));
  write_file(path, R"({"query_id":4,"position":-1,"exit_suffix_id":1})"
                   "\n");
  EXPECT_THROW(read_answer_requests(path), std::runtime_error);
  EXPECT_THROW(read_answer_requests(path.parent_path() / "none"), std::runtime_error);
}

TEST(AnswerCache, KeepsWhatEarlierRunsAnsweredAndTheOrderOfKeys) {
  const fs::path dir = fresh_dir("answer_cache") / "out";
  {
    AnswerCache cache(dir, manifest());
    cache.add(answer(4, 9));
    EXPECT_FALSE(fs::exists(dir / "manifest.json"));
    cache.commit();
  }
  const std::string first = read(dir / "manifest.json");
  AnswerCache cache(dir, manifest());
  EXPECT_EQ(cache.size(), 1u);
  EXPECT_TRUE(cache.contains({4, 9, 0}));
  EXPECT_FALSE(cache.contains({4, 9, 1}));
  EXPECT_THROW(cache.add(answer(4, 9)), std::invalid_argument);
  cache.commit();  // Nothing was added, so nothing changes.
  EXPECT_EQ(read(dir / "manifest.json"), first);
  cache.add(answer(4, 9, 1));
  cache.add(answer(0, 30));
  EXPECT_EQ(read(dir / "manifest.json"), first);  // Still complete, as it was.
  EXPECT_EQ(read(dir / "answers.jsonl"), text({answer(4, 9)}));
  cache.commit();
  EXPECT_EQ(read(dir / "answers.jsonl"), text({answer(0, 30), answer(4, 9), answer(4, 9, 1)}));
  const JsonDocument doc = JsonDocument::read_file(dir / "manifest.json");
  EXPECT_EQ(doc.root().at("kind").as_string(), "answers");
  EXPECT_EQ(doc.root().at("files").at("answers.jsonl").as_string(),
            sha256_file_hex(dir / "answers.jsonl"));
  EXPECT_FALSE(fs::exists(dir / "manifest.json.partial"));
  EXPECT_FALSE(fs::exists(dir / "answers.jsonl.partial"));
}

TEST(AnswerCache, ResumesAnInterruptedRunWithoutItsCutOffRecord) {
  const fs::path dir = fresh_dir("answer_cache_resume");
  {
    AnswerCache cache(dir, manifest());
    cache.add(answer(4, 9));
    cache.add(answer(0, 3));
  }
  std::string left = read(dir / "answers.jsonl.partial");
  left.resize(left.size() - 4);
  write_file(dir / "answers.jsonl.partial", left);
  AnswerCache cache(dir, manifest());
  EXPECT_EQ(cache.size(), 1u);
  cache.add(answer(0, 3));
  cache.commit();
  EXPECT_EQ(read(dir / "answers.jsonl"), text({answer(0, 3), answer(4, 9)}));
}

// commit() removes the old manifest, renames the answers, and writes the new manifest.
TEST(AnswerCache, ResumesARunStoppedWhileItCommitted) {
  const fs::path dir = fresh_dir("answer_cache_commit");
  AnswerCache(dir, manifest()).add(answer(4, 9));
  fs::rename(dir / "answers.jsonl.partial", dir / "answers.jsonl");
  AnswerCache cache(dir, manifest());
  EXPECT_EQ(cache.size(), 1u);
  cache.commit();
  EXPECT_EQ(read(dir / "answers.jsonl"), text({answer(4, 9)}));
  EXPECT_TRUE(fs::exists(dir / "manifest.json"));
  EXPECT_FALSE(fs::exists(dir / "manifest.json.partial"));
}

TEST(AnswerCache, RefusesADirectoryOfOtherSettingsOrChangedAnswers) {
  const fs::path dir = fresh_dir("answer_cache_refuse");
  AnswerCache(dir, manifest()).add(answer(4, 9));
  EXPECT_NE(error_of(dir, manifest(64)).find("another sampling"), std::string::npos);
  AnswerCache(dir, manifest()).commit();
  EXPECT_NE(error_of(dir, manifest(64)).find("another sampling"), std::string::npos);
  EXPECT_EQ(error_of(dir, manifest()), "");
  write_file(dir / "answers.jsonl", text({answer(4, 10)}));
  EXPECT_NE(error_of(dir, manifest()).find("SHA-256"), std::string::npos);
  fs::remove(dir / "manifest.json");
  EXPECT_NE(error_of(dir, manifest()).find("without a manifest"), std::string::npos);
}

}  // namespace
