// `nanoinfer answers` end to end on a tiny random model (label "gpu").
#include "nanoinfer/runtime/answers.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "nanoinfer/io/answers.h"
#include "nanoinfer/io/json.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/decode.h"
#include "support/fake_traces.h"

namespace {

namespace fs = std::filesystem;
using namespace nanoinfer::test_support;
using nanoinfer::io::JsonDocument;
using nanoinfer::runtime::answers;
using nanoinfer::runtime::AnswersOptions;

class Answers : public ::testing::Test {
 protected:
  AnswersOptions options(const std::string& out, const std::string& requests = "") {
    AnswersOptions o{
        .traces_dir = f_.traces, .model_dir = f_.model, .out_dir = dir_ / out, .requests = {}};
    if (!requests.empty()) {
      o.requests = dir_ / (out + ".requests.jsonl");
      write_file(o.requests, requests);
    }
    return o;
  }
  static std::string request(int query, int position, int suffix) {
    return R"({"query_id":)" + std::to_string(query) + R"(,"position":)" +
           std::to_string(position) + R"(,"exit_suffix_id":)" + std::to_string(suffix) + "}\n";
  }
  static std::string read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  }
  std::string run(const AnswersOptions& o) {
    std::ostringstream log;
    answers(o, log);
    return log.str();
  }
  std::string error_of(const AnswersOptions& o) {
    try {
      run(o);
    } catch (const std::exception& e) {
      return e.what();
    }
    return "";
  }
  // The record of an exit answer, from a sequence of its own.
  std::string expected(int trace, int position, int suffix) {
    std::vector<std::int32_t> ids = f_.prompts[trace];
    ids.insert(ids.end(), f_.outputs[trace].begin(), f_.outputs[trace].begin() + position);
    const std::vector<std::vector<std::int32_t>> suffixes = {{5, 50}, {5, 51, 52}};
    ids.insert(ids.end(), suffixes[suffix].begin(), suffixes[suffix].end());
    nanoinfer::model::CausalLm model(nanoinfer::model::load_model(f_.model), 64);
    nanoinfer::runtime::KvCache cache(model.config(), {.capacity = 64});
    const std::vector<std::int32_t> eos = {7, 9};
    const auto g = nanoinfer::runtime::decode(model, cache, cache.main(0), ids, eos, 6);
    return nanoinfer::io::answer_json(
               {.key = {trace == 0 ? 0u : 4u, position, static_cast<std::uint32_t>(suffix)},
                .seed = 7,
                .output_ids = g.output_ids,
                .finish_reason = nanoinfer::runtime::finish_reason_name(g.finish_reason)}) +
           "\n";
  }

  const FakeTraces f_ = write_fake_traces("engine_answers");
  const fs::path dir_ = fresh_dir("engine_answers_out");
};

TEST_F(Answers, WritesTheExitAnswerOfEachRequest) {
  const auto o = options("a", request(4, 0, 1) + request(0, 33, 0) + request(0, 5, 1) +
                                  request(0, 5, 0) + request(0, 5, 0));
  run(o);
  EXPECT_EQ(read(o.out_dir / "answers.jsonl"),
            expected(0, 5, 0) + expected(0, 5, 1) + expected(0, 33, 0) + expected(1, 0, 1));
  const JsonDocument doc = JsonDocument::read_file(o.out_dir / "manifest.json");
  EXPECT_EQ(doc.root().at("kind").as_string(), "answers");
  EXPECT_EQ(doc.root().at("sampling").at("temperature").as_double(), 0.0);
  EXPECT_EQ(doc.root().at("sampling").at("max_new_tokens").as_int64(), 6);
  EXPECT_EQ(doc.root().at("seeds")[0].as_int64(), 7);
  EXPECT_EQ(doc.root().at("inputs")[0].at("kind").as_string(), "traces");
  EXPECT_EQ(doc.root().at("inputs")[0].at("path").as_string(), f_.traces.string());
  EXPECT_EQ(doc.root().at("inputs")[1].at("kind").as_string(), "runspec");
}

TEST_F(Answers, GivesTheSameBytesAtEveryBatchWithOrWithoutCudaGraphs) {
  AnswersOptions want = options("batch16");
  want.step_stride = 1;
  run(want);
  for (const auto& [batch, graphs] : {std::pair{1, true}, std::pair{3, false}}) {
    AnswersOptions o = options("batch" + std::to_string(batch));
    o.step_stride = 1;
    o.batch = batch;
    o.cuda_graphs = graphs;
    run(o);
    EXPECT_EQ(read(o.out_dir / "answers.jsonl"), read(want.out_dir / "answers.jsonl")) << batch;
  }
}

// For correctness labels (docs/SPEC.md §6.6).
TEST_F(Answers, AnswersAtEveryNthStepCheckpoint) {
  AnswersOptions o = options("steps");
  o.step_stride = 2;
  o.exit_suffix_id = 1;
  run(o);  // The steps end at 2, 5, 20, and 30.
  EXPECT_EQ(read(o.out_dir / "answers.jsonl"), expected(0, 2, 1) + expected(0, 20, 1));
}

TEST_F(Answers, KeepsTheAnswersOfEarlierRuns) {
  auto o = options("cached", request(0, 5, 0));
  run(o);
  o.traces_dir = f_.traces.parent_path() / "." / f_.traces.filename() / "";  // The same directory.
  EXPECT_NE(run(o).find("1 exit answers asked for, 1 of them cached"), std::string::npos);
  write_file(o.requests, request(0, 5, 0) + request(0, 2, 0));
  EXPECT_NE(run(o).find("2 exit answers asked for, 1 of them cached"), std::string::npos);
  EXPECT_EQ(read(o.out_dir / "answers.jsonl"), expected(0, 2, 0) + expected(0, 5, 0));
}

TEST_F(Answers, RefusesWhatItCannotAnswerBeforeWritingAnything) {
  EXPECT_NE(error_of(options("r", request(1, 0, 0))).find("no trace"), std::string::npos);
  EXPECT_NE(error_of(options("r", request(0, 34, 0))).find("only up to 33"), std::string::npos);
  EXPECT_NE(error_of(options("r", request(0, 3, 2))).find("no variant 2"), std::string::npos);
  EXPECT_NE(error_of(options("r")).find("either"), std::string::npos);
  AnswersOptions both = options("r", request(0, 3, 0));
  both.step_stride = 1;
  EXPECT_NE(error_of(both).find("either"), std::string::npos);
  AnswersOptions none = options("r");
  none.step_stride = 0;
  EXPECT_NE(error_of(none).find("at least 1"), std::string::npos);
  AnswersOptions other = options("r", request(0, 3, 0));
  other.model_dir = write_runnable_qwen2("engine_answers_other", LmHead::kCopyOfEmbeddings);
  EXPECT_NE(error_of(other).find("not the ones the traces were made with"), std::string::npos);
  EXPECT_FALSE(fs::exists(dir_ / "r"));
}

TEST_F(Answers, RefusesARunSpecThatChangedSinceTheTraces) {
  write_file(f_.spec / "manifest.json", read(f_.spec / "manifest.json") + "\n");
  EXPECT_NE(error_of(options("r", request(0, 3, 0))).find("changed since the traces"),
            std::string::npos);
}

}  // namespace
