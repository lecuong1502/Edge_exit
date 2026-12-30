// Replay (docs/SPEC.md §6.4, §6.5): signals and a sweep in, exit decisions out. The committed
// tests/data/signals/, sweep.json, and decisions/ are the contract; their values are made up, and
// the decisions were worked out by hand.
#include "nanoinfer/replay/replay.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"
#include "nanoinfer/replay/sweep.h"

namespace {

namespace fs = std::filesystem;
using nanoinfer::io::JsonDocument;
using nanoinfer::io::sha256_file_hex;
using nanoinfer::replay::read_sweep;
using nanoinfer::replay::replay;

const fs::path kData = fs::path(EDGEEXIT_TEST_DATA_DIR);

std::string read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

void write(const fs::path& path, const std::string& text) {
  std::ofstream(path, std::ios::binary) << text;
}

std::string replaced(std::string text, const std::string& from, const std::string& to) {
  const auto at = text.find(from);
  EXPECT_NE(at, std::string::npos) << from;
  return at == std::string::npos ? text : text.replace(at, from.size(), to);
}

class ReplayTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() / "nanoinfer_replay" /
           ::testing::UnitTest::GetInstance()->current_test_info()->name();
    fs::remove_all(dir_);
    fs::create_directories(dir_);
    signals_ = dir_ / "in";
    out_ = dir_ / "out";
    fs::copy(kData / "signals", signals_, fs::copy_options::recursive);
    rules_ = dir_ / "sweep.json";
    fs::copy_file(kData / "sweep.json", rules_);
  }

  // Changes a file of the signals directory, and, unless told not to, its hash in the manifest.
  void edit(const std::string& name, const std::string& from, const std::string& to,
            bool rehash = true) {
    const std::string before = sha256_file_hex(signals_ / name);
    write(signals_ / name, replaced(read(signals_ / name), from, to));
    if (rehash && name != "manifest.json") {
      edit("manifest.json", before, sha256_file_hex(signals_ / name));
    }
  }

  // What replay() throws, or "". It must then leave no output.
  std::string error() {
    try {
      replay(signals_, rules_, out_, log_);
    } catch (const std::runtime_error& e) {
      EXPECT_FALSE(fs::exists(out_ / "decisions.jsonl"));
      return e.what();
    }
    return "";
  }

  fs::path dir_, signals_, rules_, out_;
  std::ostringstream log_;
};

#define EXPECT_CONTAINS(text, part) EXPECT_NE((text).find(part), std::string::npos) << (text)

TEST_F(ReplayTest, DecidesAsWorkedOutByHand) {
  replay(signals_, rules_, out_, log_);
  EXPECT_EQ(read(out_ / "decisions.jsonl"), read(kData / "decisions" / "decisions.jsonl"));
  EXPECT_EQ(read(out_ / "configs.jsonl"), read(kData / "decisions" / "configs.jsonl"));
}

TEST_F(ReplayTest, WritesTheManifestOfTheContract) {
  nanoinfer::io::DecisionsManifest m{
      .nanoinfer_commit = "0123456789abcdef0123456789abcdef01234567",
      .model_id = "test/tiny",
      .model_revision = "abc123",
      .precision = "bf16",
      .benchmark = "bench",
      .split = "test",
      .seeds = {7},
      .extractors = {"dynasor@1", "eat@1", "rom@1"},
      .inputs = {{.kind = "signals",
                  .path = "data/signals/tiny/bench/bf16/seed7",
                  .manifest_sha256 = sha256_file_hex(kData / "signals" / "manifest.json")}}};
  const fs::path want = kData / "decisions";
  EXPECT_EQ(nanoinfer::io::manifest_json(
                m, "2026-12-30T05:01:02Z",
                {{"configs.jsonl", sha256_file_hex(want / "configs.jsonl")},
                 {"decisions.jsonl", sha256_file_hex(want / "decisions.jsonl")}}),
            read(want / "manifest.json"));

  // And replay() fills it in from the signals.
  replay(signals_, rules_, out_, log_);
  const JsonDocument doc = JsonDocument::read_file(out_ / "manifest.json");
  const auto root = doc.root();
  EXPECT_EQ(root.at("kind").as_string(), "decisions");
  EXPECT_EQ(root.at("model_revision").as_string(), "abc123");
  EXPECT_EQ(root.at("seeds")[0].as_uint64(), 7u);
  EXPECT_EQ(root.at("extractors").size(), 3u);
  EXPECT_EQ(root.at("inputs")[0].at("kind").as_string(), "signals");
  EXPECT_EQ(root.at("inputs")[0].at("manifest_sha256").as_string(),
            sha256_file_hex(signals_ / "manifest.json"));
  EXPECT_EQ(root.at("files").at("decisions.jsonl").as_string(),
            sha256_file_hex(out_ / "decisions.jsonl"));
}

TEST_F(ReplayTest, NamesOnlyTheExtractorsTheRulesRead) {
  write(rules_, R"({"rules": [{"rule": "budget", "exit_suffix_id": 0, "tokens": 5}]})");
  replay(signals_, rules_, out_, log_);
  EXPECT_EQ(JsonDocument::read_file(out_ / "manifest.json").root().at("extractors").size(), 0u);
}

TEST_F(ReplayTest, ReadsScoresAsTheFloatsTheOnlineRunHas) {
  // 0.95f is less than 0.95. A replay that kept the double 0.95 of the text would disagree with an
  // online run about a threshold just below.
  write(rules_, R"({"rules": [{"rule": "threshold", "extractor": "rom@1", "exit_suffix_id": 3,
                               "threshold": 0.94999999}]})");
  replay(signals_, rules_, out_, log_);
  EXPECT_CONTAINS(read(out_ / "decisions.jsonl"), R"("query_id":4,"seed":7,"rule":"threshold",)"
                                                  R"("config":0,"exit_pos":null)");
}

TEST_F(ReplayTest, RefusesToOverwriteDecisions) {
  replay(signals_, rules_, out_, log_);
  const std::string before = read(out_ / "manifest.json");
  EXPECT_THROW(replay(signals_, rules_, out_, log_), std::runtime_error);
  EXPECT_EQ(read(out_ / "manifest.json"), before);
}

TEST_F(ReplayTest, RefusesAnotherSchemaVersion) {
  edit("manifest.json", R"("schema_version": 1)", R"("schema_version": 2)");
  EXPECT_CONTAINS(error(), "schema_version 2");
}

TEST_F(ReplayTest, RefusesAnotherKind) {
  edit("manifest.json", R"("kind": "signals")", R"("kind": "answers")");
  EXPECT_CONTAINS(error(), "expected 'signals'");
}

TEST_F(ReplayTest, RefusesAManifestWithoutARequiredField) {
  edit("manifest.json", R"("sampling")", R"("sampled")");
  EXPECT_CONTAINS(error(), "sampling");
}

TEST_F(ReplayTest, RefusesAMissingManifest) {
  fs::remove(signals_ / "manifest.json");
  EXPECT_CONTAINS(error(), "missing");
}

TEST_F(ReplayTest, RefusesSignalsThatChangedSinceTheManifest) {
  edit("signals/eat@1.jsonl", "4.0", "4.5", /*rehash=*/false);
  EXPECT_CONTAINS(error(), "SHA-256 of signals/eat@1.jsonl");
}

TEST_F(ReplayTest, RefusesATraceIndexThatChangedSinceTheManifest) {
  edit("trace_index.jsonl", "40", "41", /*rehash=*/false);
  EXPECT_CONTAINS(error(), "SHA-256 of trace_index.jsonl");
}

TEST_F(ReplayTest, RefusesAnExtractorVersionTheSignalsDoNotHave) {
  write(rules_, replaced(read(rules_), "eat@1", "eat@2"));
  EXPECT_CONTAINS(error(), "no extractor eat@2");
}

TEST_F(ReplayTest, RefusesTracesThatChangedSinceTheSignals) {
  const fs::path traces = dir_ / "traces";
  fs::create_directories(traces);
  write(traces / "manifest.json", "{}");
  edit("manifest.json", "data/traces/tiny/bench/bf16/seed7", traces.string());
  EXPECT_CONTAINS(error(), "changed since");
  edit("manifest.json", std::string(64, 'a'), sha256_file_hex(traces / "manifest.json"));
  EXPECT_EQ(error(), "");
}

TEST_F(ReplayTest, SaysWhenItCannotCheckTheTraces) {
  EXPECT_EQ(error(), "");
  EXPECT_CONTAINS(log_.str(), "data/traces/tiny/bench/bf16/seed7");
}

TEST_F(ReplayTest, RefusesARuleThatCannotReadTheSignal) {
  write(rules_, R"({"rules": [{"rule": "k_identical", "extractor": "eat@1", "exit_suffix_id": 0,
                               "k": 2}]})");
  EXPECT_CONTAINS(error(), "eat@1");
  write(rules_, R"({"rules": [{"rule": "threshold", "extractor": "dynasor@1",
                               "exit_suffix_id": 0, "threshold": 2}]})");
  EXPECT_CONTAINS(error(), "dynasor@1");
}

TEST_F(ReplayTest, RefusesRecordsThatDoNotFitTheirTrace) {
  struct Case {
    std::string file, from, to, error;
  };
  const std::string eat = "signals/eat@1.jsonl", rom = "signals/rom@1.jsonl";
  const std::vector<Case> cases = {
      {eat, "[10,20,30]", "[10,30,20]", "increase"},
      {eat, "[10,20,30]", "[10,20,20]", "increase"},
      {eat, "[10,20,30]", "[10,20,41]", "last_exit_pos"},
      {eat, "[10,20,30]", "[-1,20,30]", "position"},
      {eat, "[10,20,30]", "[10,20]", "3 values"},
      {eat, "[4.0,4.0,4.0]", "[4.0,[4],4.0]", "mix"},
      {eat, "[4.0,4.0,4.0]", "[4.0,1e99,4.0]", "float"},
      {eat, R"({"query_id":4)", R"({"query_id":5)", "trace_index.jsonl"},
      {eat, R"({"query_id":4,"seed":7)", R"({"query_id":4,"seed":8)", "trace_index.jsonl"},
      {rom, "[0,0,2,2]", "[0,0,2,5]", "exit position"},
      {rom, "[0,0,2,2]", "[0,0,2]", "exit_positions"},
      {"trace_index.jsonl", R"({"query_id":4)", R"({"query_id":0)", "twice"},
      {"trace_index.jsonl", R"("seed":7)", R"("seed":8)", "seed"},
  };
  for (const Case& c : cases) {
    fs::remove_all(signals_);
    fs::copy(kData / "signals", signals_, fs::copy_options::recursive);
    edit(c.file, c.from, c.to);
    const std::string got = error();
    EXPECT_CONTAINS(got, c.error) << c.to;
    EXPECT_CONTAINS(got, fs::path(c.file).filename().string()) << c.to;
  }
}

TEST_F(ReplayTest, RefusesASignalFileThatStopsEarly) {
  const std::string text = read(signals_ / "signals/eat@1.jsonl");
  edit("signals/eat@1.jsonl", text.substr(text.find('\n') + 1), "");
  EXPECT_CONTAINS(error(), "1 of 2 traces");
}

TEST(Sweep, TakesEveryCombinationWithTheLastParameterFastest) {
  const fs::path path = fs::temp_directory_path() / "nanoinfer_sweep_grid.json";
  write(path, R"({"rules": [{"rule": "ema_variance", "extractor": "eat@1", "exit_suffix_id": 0,
      "alpha": [0.1, 0.2], "delta": [1, 2, 3], "from_first": [true, false], "debias": false,
      "warmup": 26}]})");
  const auto configs = read_sweep(path);
  ASSERT_EQ(configs.size(), 12u);
  auto params = [&](std::size_t i) { return std::get<exitrules::EmaVariance>(configs[i].params); };
  EXPECT_EQ(params(0).alpha, 0.1);
  EXPECT_EQ(params(0).delta, 1.0);
  EXPECT_TRUE(params(0).from_first);
  EXPECT_FALSE(params(1).from_first);
  EXPECT_EQ(params(2).delta, 2.0);
  EXPECT_EQ(params(6).alpha, 0.2);
  EXPECT_EQ(params(11).warmup, 26);
}

TEST(Sweep, NamesWhatIsWrongInTheRulesFile) {
  const std::map<std::string, std::string> cases = {
      {R"({"rules": []})", "no rules"},
      {R"({"rules": [{"rule": "nap"}]})", "unknown rule 'nap'"},
      {R"({"rules": [{"rule": "never"}], "seed": 1})", "seed"},
      {R"({"rules": [{"rule": "never", "tokens": 5}]})", "tokens"},
      {R"({"rules": [{"rule": "never", "exit_suffix_id": 0}]})", "exit_suffix_id"},
      {R"({"rules": [{"rule": "budget", "tokens": 5}]})", "exit_suffix_id"},
      {R"({"rules": [{"rule": "budget", "exit_suffix_id": 256, "tokens": 5}]})", "exit_suffix_id"},
      {R"({"rules": [{"rule": "budget", "exit_suffix_id": 0, "tokens": []}]})", "tokens"},
      {R"({"rules": [{"rule": "budget", "exit_suffix_id": 0, "tokens": 0}]})", "tokens"},
      {R"({"rules": [{"rule": "budget", "exit_suffix_id": 0, "tokens": 5, "extractor": "a@1"}]})",
       "extractor"},
      {R"({"rules": [{"rule": "threshold", "exit_suffix_id": 0, "threshold": 1}]})", "extractor"},
      {R"({"rules": [{"rule": "threshold", "exit_suffix_id": 0, "extractor": "a@1"}]})",
       "threshold"},
  };
  const fs::path path = fs::temp_directory_path() / "nanoinfer_sweep_bad.json";
  for (const auto& [text, want] : cases) {
    write(path, text);
    try {
      (void)read_sweep(path);
      ADD_FAILURE() << text;
    } catch (const std::runtime_error& e) {
      EXPECT_CONTAINS(std::string(e.what()), want);
      EXPECT_CONTAINS(std::string(e.what()), "nanoinfer_sweep_bad.json");
    }
  }
}

}  // namespace
