// The output directory of `nanoinfer generate` and `signals`: partial files, resuming, and the
// manifest written last (docs/SPEC.md §5, §6.3). CUDA-free, built and tested by CI.
#include "nanoinfer/io/output_dir.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"

namespace {

namespace fs = std::filesystem;
using nanoinfer::io::JsonDocument;
using nanoinfer::io::manifest_text;
using nanoinfer::io::OutputDir;
using nanoinfer::io::TracesManifest;

const std::vector<std::uint32_t> kQueries = {0, 4, 9};
const std::vector<std::string> kFiles = {"traces.jsonl", "logit_hashes.jsonl"};

TracesManifest manifest() {
  return {.nanoinfer_commit = "c0ffee",
          .model_id = "test/tiny",
          .model_revision = "abc123",
          .precision = "bf16",
          .lm_head_dtype = "bf16",
          .checkpoint_sha256 = {{"model.safetensors", "d"}},
          .benchmark = "bench",
          .split = "test",
          .seed = 7,
          .sampling = {.temperature = 0.6, .top_p = 0.95, .top_k = 20, .max_new_tokens = 64},
          .device = {.name = "gpu", .driver = "1", .cuda = "12.9", .sm_count = 20},
          .inputs = {}};
}

std::string record(std::uint32_t query_id, const std::string& what) {
  return R"({"query_id":)" + std::to_string(query_id) + R"(,"what":")" + what + "\"}";
}

std::string read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

class OutputDirTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() / "nanoinfer_output_dir" /
           ::testing::UnitTest::GetInstance()->current_test_info()->name();
    fs::remove_all(dir_);
  }
  // A run that writes the records of `queries` and stops without committing, as if interrupted.
  void interrupted(std::size_t queries, const TracesManifest& m = manifest()) {
    OutputDir run(dir_, manifest_text(m), kFiles, kQueries, true);
    for (std::size_t q = 0; q < queries; ++q) {
      run.write_records(
          std::vector<std::string>{record(kQueries[q], "trace"), record(kQueries[q], "hashes")});
    }
  }
  std::string error_of(const TracesManifest& m, std::vector<std::string> files = kFiles,
                       bool may_resume = true) {
    try {
      OutputDir(dir_, manifest_text(m), std::move(files), kQueries, may_resume);
    } catch (const std::runtime_error& e) {
      return e.what();
    }
    return "";
  }
  fs::path dir_;
};

TEST_F(OutputDirTest, WritesPartialFilesThenTheDataAndManifestOnCommit) {
  OutputDir run(dir_, manifest_text(manifest()), kFiles, kQueries, true);
  EXPECT_EQ(run.resumed(), 0u);
  run.write_records(std::vector<std::string>{record(0, "trace"), record(0, "hashes")});
  EXPECT_TRUE(fs::exists(dir_ / "traces.jsonl.partial"));
  EXPECT_TRUE(fs::exists(dir_ / "manifest.json.partial"));
  EXPECT_FALSE(fs::exists(dir_ / "manifest.json"));
  run.commit();
  EXPECT_EQ(read(dir_ / "traces.jsonl"), record(0, "trace") + "\n");
  EXPECT_FALSE(fs::exists(dir_ / "traces.jsonl.partial"));
  EXPECT_FALSE(fs::exists(dir_ / "manifest.json.partial"));
  const JsonDocument doc = JsonDocument::read_file(dir_ / "manifest.json");
  EXPECT_EQ(doc.root().at("kind").as_string(), "traces");
  EXPECT_EQ(doc.root().at("files").at("traces.jsonl").as_string(),
            nanoinfer::io::sha256_file_hex(dir_ / "traces.jsonl"));
  EXPECT_EQ(doc.root().at("files").at("logit_hashes.jsonl").as_string(),
            nanoinfer::io::sha256_file_hex(dir_ / "logit_hashes.jsonl"));
}

TEST_F(OutputDirTest, ResumesAfterTheRecordsEveryFileFinished) {
  interrupted(2);
  // The second hash record was cut off as it was written; the trace of query 4 is kept no more.
  std::string hashes = read(dir_ / "logit_hashes.jsonl.partial");
  hashes.resize(hashes.size() - 5);
  std::ofstream(dir_ / "logit_hashes.jsonl.partial", std::ios::binary) << hashes;

  OutputDir run(dir_, manifest_text(manifest()), kFiles, kQueries, true);
  EXPECT_EQ(run.resumed(), 1u);
  EXPECT_EQ(read(dir_ / "traces.jsonl.partial"), record(0, "trace") + "\n");
  for (std::size_t q = run.resumed(); q < kQueries.size(); ++q) {
    run.write_records(
        std::vector<std::string>{record(kQueries[q], "trace"), record(kQueries[q], "hashes")});
  }
  run.commit();
  EXPECT_EQ(read(dir_ / "traces.jsonl"),
            record(0, "trace") + "\n" + record(4, "trace") + "\n" + record(9, "trace") + "\n");
}

TEST_F(OutputDirTest, KeepsOnlyRecordsOfTheQueriesInTheirOrder) {
  interrupted(0);
  std::ofstream(dir_ / "traces.jsonl.partial") << record(0, "t") << "\n" << record(9, "t") << "\n";
  std::ofstream(dir_ / "logit_hashes.jsonl.partial") << record(0, "h") << "\n"
                                                     << record(4, "h") << "\n";
  EXPECT_EQ(OutputDir(dir_, manifest_text(manifest()), kFiles, kQueries, true).resumed(), 1u);
}

TEST_F(OutputDirTest, RefusesToResumeARunWithOtherSettingsAndNamesTheField) {
  interrupted(1);
  TracesManifest other = manifest();
  other.seed = 8;
  EXPECT_NE(error_of(other).find("another seeds"), std::string::npos) << error_of(other);
  other = manifest();
  other.sampling.max_new_tokens = 32;
  EXPECT_NE(error_of(other).find("another sampling"), std::string::npos) << error_of(other);
  EXPECT_NE(error_of(manifest(), {"traces.jsonl"}).find("another files"), std::string::npos);
  EXPECT_NE(error_of(manifest(), kFiles, false).find("cannot resume"), std::string::npos);
  EXPECT_EQ(read(dir_ / "traces.jsonl.partial"), record(0, "trace") + "\n");  // Unchanged.
}

TEST_F(OutputDirTest, ResumingDoesNotChangeTheManifestsCreationTime) {
  interrupted(1);
  const std::string before = read(dir_ / "manifest.json.partial");
  OutputDir run(dir_, manifest_text(manifest()), kFiles, kQueries, true);
  EXPECT_EQ(read(dir_ / "manifest.json.partial"), before);
}

TEST_F(OutputDirTest, OverwritesDataFilesLeftWithoutAPartialManifest) {
  fs::create_directories(dir_);
  std::ofstream(dir_ / "traces.jsonl.partial") << record(0, "old") << "\n";
  OutputDir run(dir_, manifest_text(manifest()), kFiles, kQueries, true);
  EXPECT_EQ(run.resumed(), 0u);
  EXPECT_EQ(read(dir_ / "traces.jsonl.partial"), "");
}

// commit() renames the data files one by one, then writes the manifest; a run stopped between
// them can still be resumed, and loses nothing.
TEST_F(OutputDirTest, ResumesARunStoppedWhileItCommitted) {
  interrupted(3);
  fs::rename(dir_ / "traces.jsonl.partial", dir_ / "traces.jsonl");
  OutputDir run(dir_, manifest_text(manifest()), kFiles, kQueries, true);
  EXPECT_EQ(run.resumed(), 3u);
  EXPECT_FALSE(fs::exists(dir_ / "traces.jsonl"));
  run.commit();
  EXPECT_EQ(read(dir_ / "traces.jsonl"),
            record(0, "trace") + "\n" + record(4, "trace") + "\n" + record(9, "trace") + "\n");
  EXPECT_TRUE(fs::exists(dir_ / "manifest.json"));
  EXPECT_FALSE(fs::exists(dir_ / "manifest.json.tmp"));
}

TEST_F(OutputDirTest, WritesOneRecordPerFile) {
  OutputDir run(dir_, manifest_text(manifest()), kFiles, kQueries, true);
  EXPECT_THROW(run.write_records(std::vector<std::string>{record(0, "trace")}),
               std::invalid_argument);
}

TEST_F(OutputDirTest, WritesBinariesAndFilesInDirectories) {
  const std::vector<std::string> files = {"signals/a@1.jsonl"}, binaries = {"hidden/2.bf16.bin"};
  const std::string bytes("\0\n\xff", 3);
  EXPECT_THROW(OutputDir(dir_, manifest_text(manifest()), files, kQueries, true, binaries),
               std::invalid_argument);
  OutputDir run(dir_, manifest_text(manifest()), files, kQueries, false, binaries);
  run.write_records(std::vector<std::string>{record(0, "a")});
  run.write_binary(0, std::as_bytes(std::span(bytes)));
  run.write_binary(0, std::as_bytes(std::span(bytes)));
  EXPECT_TRUE(fs::exists(dir_ / "hidden/2.bf16.bin.partial"));
  run.commit();
  EXPECT_EQ(read(dir_ / "signals/a@1.jsonl"), record(0, "a") + "\n");
  EXPECT_EQ(read(dir_ / "hidden/2.bf16.bin"), bytes + bytes);
  const JsonDocument doc = JsonDocument::read_file(dir_ / "manifest.json");
  EXPECT_EQ(doc.root().at("files").at("hidden/2.bf16.bin").as_string(),
            nanoinfer::io::sha256_file_hex(dir_ / "hidden/2.bf16.bin"));
  EXPECT_TRUE(doc.root().at("files").contains("signals/a@1.jsonl"));
}

TEST_F(OutputDirTest, ChecksTheDirectoryBeforeAManifestExists) {
  interrupted(1);
  EXPECT_NO_THROW(OutputDir::check(dir_, kFiles, true));
  EXPECT_THROW(OutputDir::check(dir_, kFiles, false), std::runtime_error);
  EXPECT_THROW(OutputDir::check("/proc/nanoinfer_cannot_create", kFiles, true), std::exception);
}

TEST_F(OutputDirTest, RefusesAFinishedRun) {
  for (const char* name : {"manifest.json", "logit_hashes.jsonl"}) {
    fs::remove_all(dir_);
    fs::create_directories(dir_);
    std::ofstream(dir_ / name) << "{}\n";
    EXPECT_NE(error_of(manifest()).find("exists already"), std::string::npos) << name;
    EXPECT_FALSE(fs::exists(dir_ / "manifest.json.partial")) << name;
  }
}

}  // namespace
