// `nanoinfer generate` end to end on a tiny random model (label "gpu").
#include "nanoinfer/runtime/generate.h"

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "nanoinfer/commit.h"
#include "nanoinfer/device.h"
#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"
#include "nanoinfer/io/trace.h"
#include "nanoinfer/runtime/decode.h"
#include "support/fake_model.h"
#include "support/fake_run_spec.h"

namespace {

namespace fs = std::filesystem;
using namespace nanoinfer::test_support;
using nanoinfer::io::JsonDocument;
using nanoinfer::runtime::decode;
using nanoinfer::runtime::DecodeOptions;
using nanoinfer::runtime::generate;
using nanoinfer::runtime::GenerateOptions;

class Generate : public ::testing::Test {
 public:
  GenerateOptions options(const FakeRunSpec& spec = {}) {
    return {.spec_dir = write_run_spec("gen_spec", spec),
            .model_dir = write_runnable_qwen2("gen_model"),
            .out_dir = fresh_dir("gen_out") / "run",
            .greedy = true};
  }
  static std::string read_all(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  }
  // Makes a finished run look interrupted after its last query: its data files and manifest go
  // back to .partial, and the manifest's file hashes, which a run writes only at the end, are
  // blanked.
  static void interrupt(const fs::path& dir, const std::vector<std::string>& files) {
    for (const std::string& name : files) {
      fs::rename(dir / name, dir / (name + ".partial"));
    }
    std::string manifest = read_all(dir / "manifest.json");
    const std::size_t block = manifest.find("\"files\": {");
    manifest = manifest.substr(0, block) +
               std::regex_replace(manifest.substr(block), std::regex("\"[0-9a-f]{64}\""), "\"\"");
    fs::remove(dir / "manifest.json");
    write_file(dir / "manifest.json.partial", manifest);
  }
  static std::vector<std::string> lines(const fs::path& path) {
    std::ifstream in(path);
    std::vector<std::string> out;
    for (std::string line; std::getline(in, line);) out.push_back(line);
    return out;
  }
  // The message of the exception generate() throws.
  static std::string error_of(const GenerateOptions& o) {
    std::ostringstream log;
    try {
      generate(o, log);
    } catch (const std::exception& e) {
      return e.what();
    }
    return "";
  }
  std::ostringstream log_;
};

// Each record must equal decode() with the same settings and key, logprobs bit for bit.
void expect_records_equal_decode(const GenerateOptions& o, const DecodeOptions& settings,
                                 std::optional<std::uint64_t> seed) {
  const auto out = Generate::lines(o.out_dir / "traces.jsonl");
  ASSERT_EQ(out.size(), 2u);
  nanoinfer::model::CausalLm model(nanoinfer::model::load_model(o.model_dir), 64);
  nanoinfer::runtime::KvCache cache(model.config(), {.capacity = 64});
  const std::vector<std::vector<std::int32_t>> prompts = {{1, 2, 3}, {99}};
  const std::vector<std::int32_t> eos = {7, 9};
  for (int i = 0; i < 2; ++i) {
    const JsonDocument doc = JsonDocument::parse(out[i]);
    const std::uint32_t query_id = i == 0 ? 0 : 4;
    DecodeOptions key = settings;
    key.seed = seed.value_or(0);
    key.query_id = query_id;
    const auto want = decode(model, cache, cache.main(0), prompts[i], eos, 10, key);
    EXPECT_EQ(doc.root().at("query_id").as_int64(), query_id);
    if (seed) {
      EXPECT_EQ(doc.root().at("seed").as_uint64(), *seed);
    } else {
      EXPECT_TRUE(doc.root().at("seed").is_null());  // Greedy: no seed to record.
    }
    std::vector<std::int32_t> ids;
    for (const auto& v : doc.root().at("output_ids").elements()) {
      ids.push_back(static_cast<std::int32_t>(v.as_int64()));
    }
    EXPECT_EQ(ids, want.output_ids);
    std::vector<float> logprobs;
    for (const auto& v : doc.root().at("sampled_logprobs").elements()) {
      logprobs.push_back(static_cast<float>(v.as_double()));
    }
    EXPECT_EQ(logprobs, want.sampled_logprobs);  // FP32 values survive the JSON round trip.
    EXPECT_EQ(doc.root().at("finish_reason").as_string(), finish_reason_name(want.finish_reason));
    const std::vector<std::vector<std::int32_t>> think_end = {{5}, {8, 6}};  // The fake spec's.
    const auto pos = nanoinfer::io::think_end_pos(want.output_ids, think_end);
    if (pos) {
      EXPECT_EQ(doc.root().at("think_end_pos").as_int64(), *pos);
    } else {
      EXPECT_TRUE(doc.root().at("think_end_pos").is_null());
    }
  }
}

TEST_F(Generate, WritesOneRecordPerQueryEqualToGreedyDecoding) {
  GenerateOptions o = options();
  o.max_new_tokens = 10;
  generate(o, log_);
  expect_records_equal_decode(o, {}, std::nullopt);
}

TEST_F(Generate, SamplesWithTheRunSpecsSettingsAndTheSeed) {
  GenerateOptions o = options();  // The fake run spec samples at 0.6, top-p 0.95, top-k 20.
  o.greedy = false;
  o.seed = 0xFFFFFFFF00000003u;
  o.max_new_tokens = 10;
  generate(o, log_);
  expect_records_equal_decode(o, {.sampling = {0.6f, 0.95f, 20}}, *o.seed);
}

TEST_F(Generate, TakesTheTokenLimitFromTheRunSpecAndCanStopAfterSomeQueries) {
  FakeRunSpec spec;
  spec.temperature = 0.0;
  spec.max_new_tokens = 3;
  GenerateOptions o = options(spec);
  o.greedy = false;  // The run spec itself asks for temperature 0.
  o.max_queries = 1;
  generate(o, log_);
  const auto out = lines(o.out_dir / "traces.jsonl");
  ASSERT_EQ(out.size(), 1u);
  EXPECT_LE(JsonDocument::parse(out[0]).root().at("output_ids").size(), 3u);
}

// T3 through the CLI path (issues #11, #12, #14): a static batch writes the traces and logit
// hashes that batch 1 writes, whichever queries share a batch, with or without CUDA graphs.
TEST_F(Generate, ABatchWritesWhatBatchOneWritesWithOrWithoutCudaGraphs) {
  FakeRunSpec spec;
  spec.query_count = 5;
  spec.queries.clear();
  for (int q = 0; q < 5; ++q) {
    std::string ids;
    for (int t = 0; t < 2 + 7 * q; ++t) ids += (t ? ", " : "") + std::to_string((t * 11 + q) % 100);
    spec.queries += "{\"query_id\": " + std::to_string(q * 3) +
                    R"(, "source_id": "s", "prompt_ids": [)" + ids + R"(], "meta": {}})" + "\n";
  }
  std::vector<std::string> files;
  for (const auto& [batch, graphs] : {std::pair{1, true}, std::pair{4, true}, std::pair{2, true},
                                      std::pair{1, false}, std::pair{4, false}}) {
    GenerateOptions o = options(spec);
    o.cuda_graphs = graphs;
    o.greedy = false;
    o.seed = 5;
    o.max_new_tokens = 24;
    o.batch = batch;
    o.logit_hashes = true;
    generate(o, log_);
    files.push_back(read_all(o.out_dir / "traces.jsonl") +
                    read_all(o.out_dir / "logit_hashes.jsonl"));
  }
  for (std::size_t i = 1; i < files.size(); ++i) EXPECT_EQ(files[i], files[0]) << i;
}

// Every graph is captured before the first query, so a lack of device memory shows at once.
TEST_F(Generate, CapturesItsCudaGraphsFirstAndLogsItsSpeed) {
  // A length of 3 + 3 tokens has one bucket: one graph per row count, 1 to the batch size.
  for (const auto& [batch, graphs, expected] :
       {std::tuple{1, true, "CUDA graphs: 1 captured"},
        std::tuple{2, true, "CUDA graphs: 2 captured"}, std::tuple{2, false, "CUDA graphs: off"}}) {
    GenerateOptions o = options();
    o.max_new_tokens = 3;
    o.batch = batch;
    o.cuda_graphs = graphs;
    std::ostringstream log;
    generate(o, log);
    const std::string text = log.str();
    EXPECT_LT(text.find(expected), text.find("[1/2]")) << text;
    EXPECT_NE(text.find(" tokens in "), std::string::npos) << text;
    EXPECT_NE(text.find(" tokens/s"), std::string::npos) << text;
  }
}

// The keys of a JSON object, recursively, as "a", "a.b", ... in file order.
std::vector<std::string> key_paths(const nanoinfer::io::JsonValue& v,
                                   const std::string& prefix = "") {
  std::vector<std::string> out;
  for (const auto& [key, child] : v.members()) {
    out.push_back(prefix + std::string(key));
    if (child.is_object()) {
      for (const auto& k : key_paths(child, prefix + std::string(key) + ".")) out.push_back(k);
    }
  }
  return out;
}

// Issue #13: a batch-1 run measures each query (docs/SPEC.md §6.7) without changing an output bit.
TEST_F(Generate, MeasuresEachQueryAtBatchOneAndChangesNoOutputBit) {
  GenerateOptions plain = options();
  plain.greedy = false;
  plain.seed = 3;
  plain.max_new_tokens = 10;
  generate(plain, log_);
  GenerateOptions o = plain;
  o.out_dir = fresh_dir("gen_measured") / "run";
  o.measure = true;
  o.idle_window = std::chrono::milliseconds(200);
  std::ostringstream log;
  generate(o, log);

  const auto outputs = lines(o.out_dir / "traces.jsonl");
  EXPECT_EQ(outputs, lines(plain.out_dir / "traces.jsonl"));
  const auto records = lines(o.out_dir / "measurements.jsonl");
  ASSERT_EQ(records.size(), 2u);
  EXPECT_FALSE(fs::exists(o.out_dir / "measurements.jsonl.partial"));
  const auto fixture = lines(fs::path(EDGEEXIT_TEST_DATA_DIR) / "measurements.jsonl");
  const std::vector<std::int64_t> prompt_tokens = {3, 1};
  for (std::size_t i = 0; i < 2; ++i) {
    const JsonDocument doc = JsonDocument::parse(records[i]);
    const auto& r = doc.root();
    EXPECT_EQ(key_paths(r), key_paths(JsonDocument::parse(fixture[0]).root())) << records[i];
    EXPECT_EQ(r.at("query_id").as_int64(),
              JsonDocument::parse(outputs[i]).root().at("query_id").as_int64());
    EXPECT_EQ(r.at("seed").as_uint64(), 3u);
    EXPECT_EQ(r.at("prompt_tokens").as_int64(), prompt_tokens[i]);
    EXPECT_EQ(
        r.at("output_tokens").as_int64(),
        static_cast<std::int64_t>(JsonDocument::parse(outputs[i]).root().at("output_ids").size()));
    const auto& t = r.at("time_ms");
    EXPECT_GT(t.at("prefill").as_double(), 0.0);
    EXPECT_GE(t.at("decode").as_double(), 0.0);
    EXPECT_EQ(t.at("probe").as_double(), 0.0);  // Generating traces has no side branches.
    EXPECT_EQ(t.at("answer").as_double(), 0.0);
    EXPECT_GE(r.at("wall_ms").as_double(),
              t.at("prefill").as_double() + t.at("decode").as_double());
    EXPECT_GT(r.at("idle_power_mw").as_double(), 0.0);
    EXPECT_GE(r.at("gpu").at("samples").as_int64(), 2);
  }
  const std::string text = log.str();
  EXPECT_LT(text.find("idle power"), text.find("[1/2]")) << text;
  const JsonDocument manifest = JsonDocument::read_file(o.out_dir / "manifest.json");
  EXPECT_EQ(manifest.root().at("files").at("measurements.jsonl").as_string(),
            nanoinfer::io::sha256_file_hex(o.out_dir / "measurements.jsonl"));
}

TEST_F(Generate, RefusesToMeasureABatchOrLogitHashesOrToOverwriteMeasurements) {
  GenerateOptions o = options();
  o.measure = true;
  o.batch = 2;
  EXPECT_NE(error_of(o).find("--measure needs --batch 1"), std::string::npos) << error_of(o);
  EXPECT_FALSE(fs::exists(o.out_dir));

  o.batch = 1;
  o.logit_hashes = true;  // logit_hash never runs on a measured path (docs/SPEC.md §4.7).
  EXPECT_NE(error_of(o).find("--logit-hashes"), std::string::npos) << error_of(o);
  EXPECT_FALSE(fs::exists(o.out_dir));

  o.logit_hashes = false;
  o.idle_window = std::chrono::milliseconds(0);
  EXPECT_NE(error_of(o).find("idle"), std::string::npos) << error_of(o);
  EXPECT_FALSE(fs::exists(o.out_dir));

  o.idle_window = std::chrono::milliseconds(50);
  write_file(o.out_dir / "measurements.jsonl", "{}\n");
  EXPECT_NE(error_of(o).find("exists"), std::string::npos) << error_of(o);
  EXPECT_FALSE(fs::exists(o.out_dir / "traces.jsonl"));
}

// Logit hashes go beside the traces, so that a trace record keeps the fields of docs/SPEC.md §6.3.
TEST_F(Generate, WritesLogitHashesBesideTheTracesOnlyWhenAsked) {
  GenerateOptions o = options();
  o.max_new_tokens = 3;
  generate(o, log_);
  EXPECT_FALSE(fs::exists(o.out_dir / "logit_hashes.jsonl"));

  o = options();
  o.max_new_tokens = 3;
  o.logit_hashes = true;
  generate(o, log_);
  const auto traces = lines(o.out_dir / "traces.jsonl");
  const auto hashes = lines(o.out_dir / "logit_hashes.jsonl");
  ASSERT_EQ(hashes.size(), traces.size());
  for (std::size_t i = 0; i < traces.size(); ++i) {
    const JsonDocument t = JsonDocument::parse(traces[i]);
    const JsonDocument h = JsonDocument::parse(hashes[i]);
    EXPECT_FALSE(t.root().contains("logit_hashes"));
    EXPECT_EQ(h.root().at("query_id").as_int64(), t.root().at("query_id").as_int64());
    ASSERT_EQ(h.root().at("logit_hashes").size(), t.root().at("output_ids").size());
    EXPECT_EQ(h.root().at("logit_hashes")[0].as_string().size(), 16u);  // Zero-padded hex.
  }
  const JsonDocument m = JsonDocument::read_file(o.out_dir / "manifest.json");
  EXPECT_EQ(m.root().at("files").at("logit_hashes.jsonl").as_string(),
            nanoinfer::io::sha256_file_hex(o.out_dir / "logit_hashes.jsonl"));
}

// Issue #14: the manifest says how the traces were made and pins the run spec (docs/SPEC.md §6.1).
TEST_F(Generate, WritesAManifestThatPinsTheModelTheRunSpecAndTheEngine) {
  GenerateOptions o = options();
  o.greedy = false;
  o.seed = 3;
  o.max_new_tokens = 5;
  generate(o, log_);
  EXPECT_FALSE(fs::exists(o.out_dir / "manifest.json.partial"));
  const JsonDocument doc = JsonDocument::read_file(o.out_dir / "manifest.json");
  const auto& m = doc.root();
  EXPECT_EQ(m.at("schema_version").as_int64(), 1);
  EXPECT_EQ(m.at("kind").as_string(), "traces");
  EXPECT_EQ(m.at("nanoinfer_commit").as_string(), nanoinfer::nanoinfer_commit());
  EXPECT_EQ(m.at("model_id").as_string(), "test/tiny");
  EXPECT_EQ(m.at("model_revision").as_string(), "abc123");
  EXPECT_EQ(m.at("precision").as_string(), "bf16");
  EXPECT_EQ(m.at("lm_head_dtype").as_string(), "bf16");
  EXPECT_EQ(m.at("checkpoint_sha256").at("model.safetensors").as_string(),
            nanoinfer::io::sha256_file_hex(o.model_dir / "model.safetensors"));
  EXPECT_EQ(m.at("benchmark").as_string(), "bench");
  EXPECT_EQ(m.at("split").as_string(), "test");
  ASSERT_EQ(m.at("seeds").size(), 1u);
  EXPECT_EQ(m.at("seeds")[0].as_uint64(), 3u);
  EXPECT_EQ(m.at("sampling").at("temperature").as_double(), 0.6);
  EXPECT_EQ(m.at("sampling").at("top_k").as_int64(), 20);
  EXPECT_EQ(m.at("sampling").at("max_new_tokens").as_int64(), 5);
  EXPECT_EQ(m.at("device").at("name").as_string(), nanoinfer::query_device(0).name);
  EXPECT_EQ(m.at("device").at("sm_count").as_int64(), nanoinfer::query_device(0).sm_count);
  EXPECT_EQ(m.at("device").at("cuda").as_string(), "12.9");
  EXPECT_FALSE(m.at("device").at("driver").as_string().empty());
  ASSERT_EQ(m.at("inputs").size(), 1u);
  EXPECT_EQ(m.at("inputs")[0].at("kind").as_string(), "runspec");
  EXPECT_EQ(m.at("inputs")[0].at("manifest_sha256").as_string(),
            nanoinfer::io::sha256_file_hex(o.spec_dir / "manifest.json"));
  EXPECT_EQ(m.at("files").at("traces.jsonl").as_string(),
            nanoinfer::io::sha256_file_hex(o.out_dir / "traces.jsonl"));
  EXPECT_FALSE(m.at("files").contains("logit_hashes.jsonl"));

  // Greedy decoding records what it used: temperature 0, and no top-p or top-k.
  GenerateOptions g = options();
  g.max_new_tokens = 5;
  generate(g, log_);
  const JsonDocument greedy = JsonDocument::read_file(g.out_dir / "manifest.json");
  EXPECT_TRUE(greedy.root().at("seeds")[0].is_null());
  EXPECT_EQ(greedy.root().at("sampling").at("temperature").as_double(), 0.0);
  EXPECT_EQ(greedy.root().at("sampling").at("top_p").as_double(), 1.0);
  EXPECT_EQ(greedy.root().at("sampling").at("top_k").as_int64(), 0);
}

// Issue #14: an interrupted run, resumed, writes the bytes an uninterrupted run writes, at any
// batch size.
TEST_F(Generate, ResumesAnInterruptedRunWithoutChangingItsTraces) {
  FakeRunSpec spec;
  spec.query_count = 3;
  spec.queries =
      "{\"query_id\": 0, \"source_id\": \"a\", \"prompt_ids\": [1, 2, 3], \"meta\": {}}\n"
      "{\"query_id\": 4, \"source_id\": \"b\", \"prompt_ids\": [99], \"meta\": {}}\n"
      "{\"query_id\": 5, \"source_id\": \"c\", \"prompt_ids\": [42, 43], \"meta\": {}}\n";
  GenerateOptions whole = options(spec);
  whole.greedy = false;
  whole.seed = 11;
  whole.max_new_tokens = 12;
  whole.logit_hashes = true;
  generate(whole, log_);

  // Interrupted after its first query: a run of one query, with its files put back as partial.
  GenerateOptions o = whole;
  o.out_dir = fresh_dir("gen_resumed") / "run";
  o.max_queries = 1;
  generate(o, log_);
  interrupt(o.out_dir, {"traces.jsonl", "logit_hashes.jsonl"});
  std::ofstream(o.out_dir / "traces.jsonl.partial", std::ios::app) << R"({"query_id":4,"se)";

  o.max_queries = std::nullopt;
  o.batch = 2;  // Changes no bit, so a run may resume at another batch size.
  std::ostringstream log;
  generate(o, log);
  EXPECT_NE(log.str().find("resuming after 1 of 3 queries"), std::string::npos) << log.str();
  EXPECT_EQ(log.str().find("[1/3]"), std::string::npos) << log.str();  // Not run again.
  for (const char* name : {"traces.jsonl", "logit_hashes.jsonl"}) {
    EXPECT_EQ(read_all(o.out_dir / name), read_all(whole.out_dir / name)) << name;
  }
  EXPECT_FALSE(fs::exists(o.out_dir / "manifest.json.partial"));
}

TEST_F(Generate, RefusesToResumeARunWithOtherSettings) {
  GenerateOptions o = options();
  o.max_new_tokens = 4;
  o.max_queries = 1;
  generate(o, log_);
  interrupt(o.out_dir, {"traces.jsonl"});
  o.max_queries = std::nullopt;
  o.max_new_tokens = 5;
  EXPECT_NE(error_of(o).find("another sampling"), std::string::npos) << error_of(o);
  o.max_new_tokens = 4;
  o.logit_hashes = true;
  EXPECT_NE(error_of(o).find("another files"), std::string::npos) << error_of(o);
  o.logit_hashes = false;
  generate(o, log_);  // With its own settings, it finishes.
  EXPECT_EQ(lines(o.out_dir / "traces.jsonl").size(), 2u);
}

TEST_F(Generate, RefusesAPrecisionItDoesNotKnow) {
  GenerateOptions o = options();
  o.precision = "int8";
  EXPECT_NE(error_of(o).find("'int8' is not supported"), std::string::npos) << error_of(o);
  EXPECT_FALSE(fs::exists(o.out_dir));
}

// T3 with quantized weights through the CLI path (#16, #17, #18), and what the manifest says of the
// model.
TEST_F(Generate, RunsAQuantizedModelWithTheSameTracesAtEveryBatchSize) {
  FakeRunSpec five;
  five.query_count = 5;
  five.queries.clear();
  for (int id = 0; id < 5; ++id) {
    five.queries += "{\"query_id\": " + std::to_string(id) +
                    ", \"source_id\": \"q\", \"prompt_ids\": [" + std::to_string(10 + id) +
                    ", 3], \"meta\": {}}\n";
  }
  const fs::path spec_dir = write_run_spec("gen_quantized_spec", five);
  for (const std::string precision : {"w4-awq", "w4-gptq", "w3", "fp8"}) {
    SCOPED_TRACE(precision);
    const QuantizedPair pair = write_quantized_pair("gen_quantized", precision);
    std::vector<std::string> files;
    for (const auto& [batch, graphs] :
         {std::pair{1, true}, std::pair{4, true}, std::pair{3, false}}) {
      GenerateOptions o = options();
      o.spec_dir = spec_dir;
      o.model_dir = pair.quantized;
      o.precision = precision;
      o.greedy = false;
      o.seed = 5;
      o.max_new_tokens = 24;
      o.batch = batch;
      o.cuda_graphs = graphs;
      o.logit_hashes = true;
      generate(o, log_);
      files.push_back(read_all(o.out_dir / "traces.jsonl") +
                      read_all(o.out_dir / "logit_hashes.jsonl"));
      const JsonDocument doc = JsonDocument::read_file(o.out_dir / "manifest.json");
      const auto& m = doc.root();
      EXPECT_EQ(m.at("precision").as_string(), precision);
      EXPECT_EQ(m.at("lm_head_dtype").as_string(), "bf16");
      EXPECT_EQ(m.at("model_id").as_string(), "test/tiny");
      ASSERT_EQ(m.at("inputs").size(), 2u);
      EXPECT_EQ(m.at("inputs")[1].at("kind").as_string(), "quantized_model");
      EXPECT_EQ(m.at("inputs")[1].at("path").as_string(), pair.quantized.string());
      EXPECT_EQ(m.at("inputs")[1].at("manifest_sha256").as_string(),
                nanoinfer::io::sha256_file_hex(pair.quantized / "manifest.json"));
    }
    EXPECT_EQ(files[1], files[0]);
    EXPECT_EQ(files[2], files[0]);
  }
}

TEST_F(Generate, RefusesWeightsOfAnotherPrecisionModelOrBuild) {
  const QuantizedPair pair = write_quantized_pair("gen_refused", "w4-awq");
  GenerateOptions o = options();
  o.model_dir = pair.quantized;
  auto refused = [&](const std::string& needle) {
    EXPECT_NE(error_of(o).find(needle), std::string::npos) << error_of(o);
    EXPECT_TRUE(!fs::exists(o.out_dir) || fs::is_empty(o.out_dir)) << needle;
  };
  refused("has W4 weights with zero points, but precision bf16 needs BF16 weights");
  o.precision = "w4-gptq";
  refused("precision w4-gptq needs W4 weights without zero points");
  o.precision = "w3";
  refused("precision w3 needs W3 weights");
  o.precision = "fp8";
  refused("precision fp8 needs FP8 weights");
  o.precision = "w4-awq";
  o.model_dir = pair.bf16;
  refused("has BF16 weights, but precision w4-awq needs W4 weights with zero points");
  o.model_dir = pair.quantized;
  FakeRunSpec other;
  other.model_revision = other.manifest_revision = "def456";
  o.spec_dir = write_run_spec("gen_spec_other", other);
  refused("is not the run spec's model");
  o.spec_dir = write_run_spec("gen_spec", {});
  // The manifest names another precision than config.json's format.
  const std::string manifest = read_all(pair.quantized / "manifest.json");
  std::string relabelled = manifest;
  relabelled.replace(relabelled.find("w4-awq"), 6, "w4-gptq");
  write_file(pair.quantized / "manifest.json", relabelled);
  refused("is a w4-gptq model, not w4-awq");
  write_file(pair.quantized / "manifest.json", manifest);
  // The weights were changed after the manifest was written.
  std::string weights = read_all(pair.quantized / "model.safetensors");
  weights.back() ^= 1;
  write_file(pair.quantized / "model.safetensors", weights);
  refused("are not the ones its manifest lists");
}

TEST_F(Generate, RefusesABatchSizeOutsideOneToSixteen) {
  for (const int batch : {0, 17}) {
    GenerateOptions o = options();
    o.batch = batch;
    EXPECT_NE(error_of(o).find("batch"), std::string::npos) << batch;
    EXPECT_FALSE(fs::exists(o.out_dir)) << batch;
  }
}

TEST_F(Generate, RefusesToSampleWithoutASeed) {
  GenerateOptions o = options();
  o.greedy = false;
  EXPECT_NE(error_of(o).find("--seed"), std::string::npos) << error_of(o);
  EXPECT_FALSE(fs::exists(o.out_dir));
}

TEST_F(Generate, RefusesToOverwriteOutputs) {
  GenerateOptions o = options();
  o.max_new_tokens = 2;
  generate(o, log_);
  EXPECT_NE(error_of(o).find("exists"), std::string::npos) << error_of(o);
}

TEST_F(Generate, AnInterruptedRunDoesNotBlockTheNext) {
  GenerateOptions o = options();
  o.max_new_tokens = 2;
  write_file(o.out_dir / "traces.jsonl.partial", "left over from an interrupted run\n");
  generate(o, log_);
  EXPECT_EQ(lines(o.out_dir / "traces.jsonl").size(), 2u);
  EXPECT_FALSE(fs::exists(o.out_dir / "traces.jsonl.partial"));
}

// Uploading real weights takes seconds, so an output directory it cannot write must fail first.
TEST_F(Generate, RefusesAnOutputDirectoryItCannotCreateBeforeLoadingWeights) {
  GenerateOptions o = options();
  const fs::path file = fresh_dir("gen_blocked") / "a_file";
  write_file(file, "not a directory\n");
  o.out_dir = file / "run";
  std::ostringstream log;
  EXPECT_THROW(generate(o, log), std::exception);
  EXPECT_EQ(log.str().find("loading weights"), std::string::npos) << log.str();
}

TEST_F(Generate, LogsWhenItLoadsWeights) {
  GenerateOptions o = options();
  o.max_new_tokens = 2;
  generate(o, log_);
  EXPECT_NE(log_.str().find("loading weights from " + o.model_dir.string()), std::string::npos)
      << log_.str();
}

TEST_F(Generate, RefusesATokenLimitThatCannotFitBeforeWritingAnything) {
  for (const std::int64_t limit :
       {std::int64_t{0}, std::int64_t{513}, std::numeric_limits<std::int64_t>::max()}) {
    GenerateOptions o = options();  // The model takes at most 512 positions.
    o.max_new_tokens = limit;
    EXPECT_NE(error_of(o), "") << limit;
    EXPECT_FALSE(fs::exists(o.out_dir)) << limit;
  }
}

TEST_F(Generate, RefusesAModelThatIsNotTheRunSpecs) {
  FakeRunSpec spec;
  spec.vocab_size = 101;  // The model has 100.
  EXPECT_NE(error_of(options(spec)).find("vocabulary"), std::string::npos);

  // A Hugging Face cache snapshot names its revision.
  GenerateOptions o = options();
  const fs::path other = fresh_dir("gen_cache") / "snapshots" / "def456";
  fs::create_directories(other.parent_path());
  fs::copy(o.model_dir, other, fs::copy_options::recursive);
  o.model_dir = other;
  EXPECT_NE(error_of(o).find("abc123"), std::string::npos) << error_of(o);
  EXPECT_FALSE(fs::exists(o.out_dir / "traces.jsonl"));
}

}  // namespace
