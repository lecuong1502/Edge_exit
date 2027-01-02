// `nanoinfer signals` end to end on a tiny random model (label "gpu").
#include "nanoinfer/runtime/signals.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "nanoinfer/io/json.h"
#include "nanoinfer/model/device_weights.h"
#include "support/fake_traces.h"

namespace {

namespace fs = std::filesystem;
using namespace nanoinfer::test_support;
using namespace nanoinfer::signals;
using nanoinfer::io::BranchKind;
using nanoinfer::io::JsonDocument;
using nanoinfer::io::RunSpec;
using nanoinfer::kernels::Bf16;
using nanoinfer::model::CausalLm;
using nanoinfer::runtime::Fork;
using nanoinfer::runtime::KvCache;
using nanoinfer::runtime::SignalsOptions;

// The tokens of a sampled probe, as a method that compares trial answers stores them.
class ProbeAnswer : public SignalExtractor {
 public:
  CheckpointRule checkpoints() const override { return {.kind = CheckpointKind::kStep}; }
  std::vector<BranchUse> side_branches() const override { return {{BranchKind::kProbe, 0}}; }
  std::vector<SignalValue> extract(TraceProbe& probe,
                                   std::span<const Checkpoint> checkpoints) override {
    std::vector<Fork> forks;
    for (const Checkpoint& c : checkpoints) forks.push_back({.position = c.position, .variant = 0});
    std::vector<SignalValue> out;
    for (auto& g : probe.decode(BranchKind::kProbe, forks)) out.emplace_back(g.output_ids);
    return out;
  }
};

ExtractorRegistry registry() {
  ExtractorRegistry r = builtin_extractors();
  r["stability@8"] = [](const RunSpec& spec) { return answer_stability(spec, 8); };
  r["dynasor@4"] = [](const RunSpec& spec) { return dynasor(spec, 4); };
  r["probe_answer@3"] = [](const RunSpec&) { return std::make_unique<ProbeAnswer>(); };
  return r;
}

class Signals : public ::testing::Test {
 protected:
  SignalsOptions options(const std::string& out) {
    return {.traces_dir = f_.traces,
            .model_dir = f_.model,
            .out_dir = dir_ / out,
            .extractors = {"probe_answer@3", "next_token_entropy@1"},
            .hidden_layers = {},
            .hidden_at = ""};
  }
  static std::string read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  }
  static std::vector<std::string> lines(const fs::path& path) {
    std::istringstream in(read(path));
    std::vector<std::string> out;
    for (std::string line; std::getline(in, line);) out.push_back(line);
    return out;
  }
  std::string run(const SignalsOptions& o) {
    std::ostringstream log;
    nanoinfer::runtime::signals(o, log, registry());
    return log.str();
  }
  std::string error_of(const SignalsOptions& o) {
    try {
      run(o);
    } catch (const std::exception& e) {
      return e.what();
    }
    return "";
  }

  FakeTraces f_ = write_fake_traces("engine_signals");
  const fs::path dir_ = fresh_dir("engine_signals_out");
};

TEST_F(Signals, IndexesTheTracesAndDescribesTheRun) {
  const auto o = options("index");
  run(o);
  EXPECT_EQ(read(o.out_dir / "trace_index.jsonl"),
            "{\"query_id\":0,\"seed\":7,\"last_exit_pos\":33}\n"
            "{\"query_id\":4,\"seed\":7,\"last_exit_pos\":2}\n");
  const JsonDocument doc = JsonDocument::read_file(o.out_dir / "manifest.json");
  EXPECT_EQ(doc.root().at("kind").as_string(), "signals");
  EXPECT_EQ(doc.root().at("extractors")[0].as_string(), "next_token_entropy@1");
  EXPECT_EQ(doc.root().at("extractors")[1].as_string(), "probe_answer@3");
  EXPECT_EQ(doc.root().at("sampling").at("max_new_tokens").as_int64(), 64);  // The traces'.
  EXPECT_EQ(doc.root().at("inputs")[0].at("kind").as_string(), "traces");
  EXPECT_TRUE(doc.root().at("files").contains("signals/probe_answer@3.jsonl"));
  EXPECT_FALSE(fs::exists(o.out_dir / "hidden"));
}

// The entropy from its definition, on logits computed one token at a time.
TEST_F(Signals, TheEntropyIsThatOfTheNextTokenAtEveryPosition) {
  const auto o = options("entropy");
  run(o);
  const JsonDocument doc =
      JsonDocument::parse(lines(o.out_dir / "signals/next_token_entropy@1.jsonl")[0]);
  EXPECT_EQ(doc.root().at("checkpoint_kind").as_string(), "every_token");
  EXPECT_EQ(doc.root().at("probe_tokens").as_int64(), 0);
  const auto values = doc.root().at("values").elements();
  ASSERT_EQ(values.size(), 33u);
  CausalLm model(nanoinfer::model::load_model(f_.model), 64);
  KvCache cache(model.config(), {.capacity = 64});
  std::vector<std::int32_t> ids = f_.prompts[0];
  ids.insert(ids.end(), f_.outputs[0].begin(), f_.outputs[0].end());
  for (int i = 0; i < 3 + 33; ++i) {
    model.forward(cache, cache.main(0), std::span(ids).subspan(i, 1), i);
    std::vector<float> z(100);
    ASSERT_EQ(cudaMemcpy(z.data(), model.logits(0, 1), 400, cudaMemcpyDeviceToHost), cudaSuccess);
    double sum = 0.0, weighted = 0.0;
    const double top = *std::max_element(z.begin(), z.end());
    for (const float x : z) {
      sum += std::exp(x - top);
      weighted += std::exp(x - top) * (x - top);
    }
    const int position = i - 2;  // Token i is output token i - 3, and the checkpoint is after it.
    if (position < 1) continue;
    EXPECT_EQ(doc.root().at("positions")[position - 1].as_int64(), position);
    EXPECT_NEAR(values[position - 1].as_double(), std::log(sum) - weighted / sum, 1e-5) << position;
  }
}

TEST_F(Signals, CountsWhatEachProbeCosts) {
  const auto o = options("cost");
  run(o);
  const auto records = lines(o.out_dir / "signals/probe_answer@3.jsonl");
  const JsonDocument doc = JsonDocument::parse(records[0]);
  std::vector<std::int64_t> positions;
  for (const auto& p : doc.root().at("positions").elements()) positions.push_back(p.as_int64());
  EXPECT_EQ(positions, (std::vector<std::int64_t>{2, 5, 20, 30}));
  // Two inserted tokens in one pass; then every decoded token but the last is run on its own.
  std::int64_t decoded = 0;
  for (const auto& answer : doc.root().at("values").elements()) {
    decoded += static_cast<std::int64_t>(answer.size()) - 1;
  }
  EXPECT_EQ(doc.root().at("probe_tokens").as_int64(), 4 * 2 + decoded);
  EXPECT_EQ(doc.root().at("probe_forwards").as_int64(), 4 * 1 + decoded);
  EXPECT_EQ(records[1], R"({"query_id":4,"seed":7,"checkpoint_kind":"step","positions":[],)"
                        R"("values":[],"probe_tokens":0,"probe_forwards":0})");
}

// Half of the vocabulary closes a box here, so that the random model's answers end at all lengths.
TEST_F(Signals, AnswerStabilityStoresTheBoxedAnswerOfAGreedyProbe) {
  FakeRunSpec spec;
  std::string braces = "\"brace_tokens\": [";
  for (int id = 50; id < 100; ++id) {
    braces += (id == 50 ? "[" : ", [") + std::to_string(id) + ", -1, -1, null]";
  }
  const auto from = spec.branches.find("\"brace_tokens\"");
  spec.branches.replace(from, spec.branches.find("]]", from) + 2 - from, braces + "]");
  f_ = write_fake_traces("engine_signals_stability", spec);
  auto o = options("stability");
  o.extractors = {"stability@8"};
  run(o);
  const JsonDocument doc = JsonDocument::parse(lines(o.out_dir / "signals/stability@8.jsonl")[0]);
  EXPECT_EQ(doc.root().at("checkpoint_kind").as_string(), "every_n");

  CausalLm model(nanoinfer::model::load_model(f_.model), 64);
  std::int64_t tokens = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    const int position = 8 * (static_cast<int>(i) + 1);
    ASSERT_EQ(doc.root().at("positions")[i].as_int64(), position);
    std::vector<std::int32_t> ids = f_.prompts[0];
    ids.insert(ids.end(), f_.outputs[0].begin(), f_.outputs[0].begin() + position);
    ids.insert(ids.end(), {43, 44});  // The third probe prompt.
    KvCache cache(model.config(), {.capacity = 64});
    const auto all =
        nanoinfer::runtime::decode(model, cache, cache.main(0), ids, std::vector{7, 9}, 5);
    const auto close = std::ranges::find_if(all.output_ids, [](int id) { return id >= 50; });
    std::vector<std::int32_t> want;
    if (close != all.output_ids.end()) want.assign(all.output_ids.begin(), close);
    std::vector<std::int32_t> got;
    for (const auto& id : doc.root().at("values")[i].elements()) {
      got.push_back(static_cast<std::int32_t>(id.as_int64()));
    }
    EXPECT_EQ(got, want) << position;
    // Two inserted tokens, and every decoded one before the last.
    const auto last = close == all.output_ids.end() ? close - 1 : close;
    tokens += 2 + (last - all.output_ids.begin());
  }
  EXPECT_EQ(doc.root().at("probe_tokens").as_int64(), tokens);
}

// Here 40 tokens close a box and 20 others are hesitation words, so that the random model's sampled
// probes end in every way.
TEST_F(Signals, DynasorStoresTheAnswerOfASampledProbeWithoutHesitation) {
  FakeRunSpec spec;
  std::string braces = "\"brace_tokens\": [", words = "\"tokens\": [";
  for (int id = 60; id < 100; ++id) {
    braces += (id == 60 ? "[" : ", [") + std::to_string(id) + ", -1, -1, null]";
  }
  for (int id = 40; id < 60; ++id) {
    words += (id == 40 ? "[" : ", [") + std::to_string(id) + ", -1]";
  }
  const auto from = spec.branches.find("\"brace_tokens\"");
  spec.branches.replace(from, spec.branches.find("]]", from) + 2 - from, braces + "]");
  const std::string old = "\"tokens\": [[70, -1], [71, -1]";
  spec.branches.replace(spec.branches.find(old), old.size(), words);
  f_ = write_fake_traces("engine_signals_dynasor", spec);
  auto o = options("dynasor");
  o.extractors = {"dynasor@4"};
  o.batch = 3;
  run(o);
  const JsonDocument doc = JsonDocument::parse(lines(o.out_dir / "signals/dynasor@4.jsonl")[0]);
  EXPECT_EQ(doc.root().at("checkpoint_kind").as_string(), "every_n");
  ASSERT_EQ(doc.root().at("positions").elements().size(), 8u);

  CausalLm model(nanoinfer::model::load_model(f_.model), 64);
  std::int64_t tokens = 0;
  int answers = 0, hesitations = 0, after_the_box = 0;
  for (std::size_t i = 0; i < 8; ++i) {
    const int position = 4 * (static_cast<int>(i) + 1);
    ASSERT_EQ(doc.root().at("positions")[i].as_int64(), position);
    KvCache cache(model.config(), {.capacity = 64, .branches = 1, .branch_capacity = 8});
    std::vector<std::int32_t> ids = f_.prompts[0];
    ids.insert(ids.end(), f_.outputs[0].begin(), f_.outputs[0].begin() + position);
    for (std::size_t t = 0; t < ids.size(); ++t) {
      model.forward(cache, cache.main(0), std::span(ids).subspan(t, 1), static_cast<int>(t));
    }
    // The whole probe, which no word and no brace ends.
    const auto all = nanoinfer::runtime::decode_side_branches(
        model, cache, {.sequence = cache.main(0), .prompt_tokens = 3, .query_id = 0, .seed = 7},
        nanoinfer::io::read_run_spec(f_.spec), BranchKind::kProbe,
        std::vector<Fork>{{.position = position, .variant = 2}}, 1)[0];
    const auto& out = all.output_ids;
    const auto word = std::ranges::find_if(out, [](int id) { return id >= 40 && id < 60; });
    const auto close = std::ranges::find_if(out, [](int id) { return id >= 60; });
    std::vector<std::int32_t> want;
    if (word == out.end() && close != out.end()) want.assign(out.begin(), close);
    std::vector<std::int32_t> got;
    for (const auto& id : doc.root().at("values")[i].elements()) {
      got.push_back(static_cast<std::int32_t>(id.as_int64()));
    }
    EXPECT_EQ(got, want) << position;
    answers += !want.empty();
    hesitations += word != out.end();
    after_the_box += word != out.end() && close < word;
    // Two inserted tokens, and every decoded one before the last. The box does not end a probe.
    const auto last = word == out.end() ? out.end() - 1 : word;
    tokens += 2 + (last - out.begin());
  }
  EXPECT_GT(answers, 0);
  EXPECT_GT(hesitations, 0);
  EXPECT_GT(after_the_box, 0);
  EXPECT_EQ(doc.root().at("probe_tokens").as_int64(), tokens);
}

TEST_F(Signals, DynasorNeedsARunSpecWithItsHesitationWords) {
  FakeRunSpec old;
  old.branches.replace(old.branches.find("dynasor.hesitation"), 18, "other");
  f_ = write_fake_traces("engine_signals_dynasor_old_spec", old);
  auto o = options("dynasor_old");
  o.extractors = {"dynasor@1"};
  EXPECT_NE(error_of(o).find("dynasor.hesitation"), std::string::npos);
  EXPECT_FALSE(fs::exists(o.out_dir));
}

// The entropy from its definition, in bits at temperature 0.6, on a sequence with no fork.
TEST_F(Signals, EatIsTheEntropyAfterTheInsertedEndOfThinking) {
  auto o = options("eat");
  o.extractors = {"eat@1"};
  run(o);
  const auto records = lines(o.out_dir / "signals/eat@1.jsonl");
  const JsonDocument doc = JsonDocument::parse(records[0]);
  EXPECT_EQ(doc.root().at("checkpoint_kind").as_string(), "step");
  const std::vector<int> positions = {2, 5, 20, 30};
  ASSERT_EQ(doc.root().at("positions").elements().size(), positions.size());
  CausalLm model(nanoinfer::model::load_model(f_.model), 64);
  for (std::size_t i = 0; i < positions.size(); ++i) {
    EXPECT_EQ(doc.root().at("positions")[i].as_int64(), positions[i]);
    std::vector<std::int32_t> ids = f_.prompts[0];
    ids.insert(ids.end(), f_.outputs[0].begin(), f_.outputs[0].begin() + positions[i]);
    ids.insert(ids.end(), {48, 5, 49});
    KvCache cache(model.config(), {.capacity = 64});
    for (std::size_t t = 0; t < ids.size(); ++t) {
      model.forward(cache, cache.main(0), std::span(ids).subspan(t, 1), static_cast<int>(t));
    }
    std::vector<float> z(100);
    ASSERT_EQ(cudaMemcpy(z.data(), model.logits(0, 1), 400, cudaMemcpyDeviceToHost), cudaSuccess);
    double sum = 0.0, entropy = 0.0;
    for (const float x : z) sum += std::exp(x / 0.6);
    for (const float x : z) entropy -= std::exp(x / 0.6) / sum * std::log2(std::exp(x / 0.6) / sum);
    EXPECT_NEAR(doc.root().at("values")[i].as_double(), entropy, 1e-5) << positions[i];
  }
  // Three inserted tokens in one pass at each checkpoint, and nothing is decoded.
  EXPECT_EQ(doc.root().at("probe_tokens").as_int64(), 4 * 3);
  EXPECT_EQ(doc.root().at("probe_forwards").as_int64(), 4);
  EXPECT_EQ(records[1], R"({"query_id":4,"seed":7,"checkpoint_kind":"step","positions":[],)"
                        R"("values":[],"probe_tokens":0,"probe_forwards":0})");
}

// It draws no token, so it needs no seed.
TEST_F(Signals, EatReadsTracesWithoutASeedAndGivesTheSameBytesBesideOtherExtractors) {
  auto alone = options("eat_alone");
  alone.extractors = {"eat@1"};
  run(alone);
  auto beside = options("eat_beside");
  beside.extractors = {"probe_answer@3", "eat@1"};
  beside.batch = 3;
  run(beside);
  EXPECT_EQ(read(alone.out_dir / "signals/eat@1.jsonl"),
            read(beside.out_dir / "signals/eat@1.jsonl"));
  f_ = write_fake_traces("engine_signals_eat_no_seed", {}, std::nullopt);
  auto greedy = options("eat_no_seed");
  greedy.extractors = {"eat@1"};
  EXPECT_EQ(error_of(greedy), "");
}

// Both of DEER's signals, on sequences with no fork. Half of the vocabulary ends a trial answer.
TEST_F(Signals, DeerIsTheMeanProbabilityOfAGreedyTrialAnswerBeforeEachCue) {
  FakeRunSpec spec;
  std::string rows;
  for (int id = 50; id < 100; ++id) {
    rows += (id == 50 ? "[" : ", [") + std::to_string(id) + ", -1, -1]";
  }
  const std::string old = "[45, 1, 1], [46, 0, -1], [47, -1, -1]";
  spec.branches.replace(spec.branches.find(old), old.size(), rows);
  const std::string cues = R"("Wait": [[30], [31]])";  // So that there are more than 10.
  std::string many = R"("Wait": [)";
  for (int id = 0; id < 100; ++id) {
    if (id == 5 || id == 8) continue;
    many += (id == 0 ? "[" : ", [") + std::to_string(id) + "]";
  }
  spec.branches.replace(spec.branches.find(cues), cues.size(), many + "]");
  f_ = write_fake_traces("engine_signals_deer", spec);
  auto o = options("deer");
  o.extractors = {"deer@1", "deer_paper@1"};
  o.batch = 4;
  run(o);
  const JsonDocument code = JsonDocument::parse(lines(o.out_dir / "signals/deer@1.jsonl")[0]);
  const JsonDocument paper =
      JsonDocument::parse(lines(o.out_dir / "signals/deer_paper@1.jsonl")[0]);
  EXPECT_EQ(code.root().at("checkpoint_kind").as_string(), "cue");
  const auto positions = paper.root().at("positions").elements();
  ASSERT_GT(positions.size(), 10u);
  ASSERT_EQ(code.root().at("positions").elements().size(), 10u);  // The code's limit.

  CausalLm model(nanoinfer::model::load_model(f_.model), 64);
  std::int64_t tokens = 0, code_tokens = 0;
  for (std::size_t i = 0; i < positions.size(); ++i) {
    std::vector<std::int32_t> ids = f_.prompts[0];
    ids.insert(ids.end(), f_.outputs[0].begin(), f_.outputs[0].begin() + positions[i].as_int64());
    ids.insert(ids.end(), {60, 61, 62});
    KvCache cache(model.config(), {.capacity = 64});
    const auto all =
        nanoinfer::runtime::decode(model, cache, cache.main(0), ids, std::vector{7, 9}, 5);
    std::size_t n = 0;  // The tokens up to the one that ends the answer.
    while (n < all.output_ids.size() && all.output_ids[n++] < 50) {
    }
    double sum = 0.0, product = 1.0;
    for (std::size_t t = 1; t < n; ++t) {
      sum += std::exp(all.sampled_logprobs[t]);
      product *= std::exp(all.sampled_logprobs[t]);
    }
    const double count = static_cast<double>(n) - 1;
    EXPECT_NEAR(paper.root().at("values")[i].as_double(),
                n < 2 ? 0.0 : std::pow(product, 1 / count), 1e-6)
        << i;
    tokens += 3 + static_cast<std::int64_t>(n) - 1;
    if (i >= 10) continue;
    EXPECT_EQ(code.root().at("positions")[i].as_int64(), positions[i].as_int64());
    EXPECT_NEAR(code.root().at("values")[i].as_double(), n < 2 ? 0.0 : sum / count, 1e-6) << i;
    code_tokens = tokens;
  }
  EXPECT_EQ(paper.root().at("probe_tokens").as_int64(), tokens);
  EXPECT_EQ(code.root().at("probe_tokens").as_int64(), code_tokens);
}

TEST_F(Signals, DeerNeedsARunSpecWithItsStopStrings) {
  FakeRunSpec old;
  old.branches.replace(old.branches.find("stop_strings"), 12, "unknown");
  f_ = write_fake_traces("engine_signals_deer_old_spec", old);
  auto o = options("deer_old");
  o.extractors = {"deer@1"};
  EXPECT_NE(error_of(o).find("stop_strings"), std::string::npos);
}

// The DEER code has a prompt of its own for GPQA.
TEST(DeerExtractor, InsertsTheInducerOfItsBenchmark) {
  RunSpec spec = nanoinfer::io::read_run_spec(write_run_spec("deer_inducer"));
  EXPECT_EQ(trial_answer_confidence(spec, DeerVersion::kCode)->side_branches()[0].variant, 4u);
  spec.benchmark = "gpqa_diamond";
  EXPECT_EQ(trial_answer_confidence(spec, DeerVersion::kCode)->side_branches()[0].variant, 5u);
}

TEST_F(Signals, ANewerRunSpecCanTakeThePlaceOfTheTracesOwn) {
  FakeRunSpec old;
  const std::string name = "\"brace_tokens\"";
  old.branches.replace(old.branches.find(name), name.size(), "\"unknown\"");
  f_ = write_fake_traces("engine_signals_old_spec", old);
  auto o = options("new_spec");
  o.extractors = {"stability@8"};
  EXPECT_NE(error_of(o).find("--spec"), std::string::npos);
  FakeRunSpec other;
  other.top_k = 3;
  o.spec_dir = write_run_spec("engine_signals_other_spec", other);
  EXPECT_NE(error_of(o).find("other main sampling settings"), std::string::npos);
  EXPECT_FALSE(fs::exists(o.out_dir));
  o.spec_dir = write_run_spec("engine_signals_new_spec");
  run(o);
  const JsonDocument doc = JsonDocument::read_file(o.out_dir / "manifest.json");
  EXPECT_EQ(doc.root().at("inputs")[1].at("path").as_string(), o.spec_dir.string());
  EXPECT_EQ(doc.root().at("inputs")[1].at("manifest_sha256").as_string(),
            nanoinfer::io::sha256_file_hex(o.spec_dir / "manifest.json"));
}

// The acceptance test of issue #24.
TEST_F(Signals, ASecondPassGivesTheSameBytesAtEveryBatchWithOrWithoutCudaGraphs) {
  const auto want = options("first");
  run(want);
  int n = 0;
  for (const auto& [batch, graphs] :
       {std::pair{16, true}, std::pair{1, true}, std::pair{3, false}}) {
    SignalsOptions o = options("again" + std::to_string(n++));
    o.batch = batch;
    o.cuda_graphs = graphs;
    std::ranges::reverse(o.extractors);
    run(o);
    for (const char* name : {"trace_index.jsonl", "signals/next_token_entropy@1.jsonl",
                             "signals/probe_answer@3.jsonl"}) {
      EXPECT_EQ(read(o.out_dir / name), read(want.out_dir / name)) << name << " at " << batch;
    }
  }
}

TEST_F(Signals, ResumesAnInterruptedPass) {
  const auto o = options("whole");
  run(o);
  // Leaves the directory as a pass that stopped after its first trace does.
  const fs::path dir = dir_ / "whole";
  std::vector<std::string> want;
  const std::vector<std::string> names = {"trace_index.jsonl", "signals/next_token_entropy@1.jsonl",
                                          "signals/probe_answer@3.jsonl"};
  std::string manifest = read(dir / "manifest.json");
  for (const std::string& name : names) {
    want.push_back(read(dir / name));
    const std::string hash = nanoinfer::io::sha256_file_hex(dir / name);
    manifest.replace(manifest.find(hash), hash.size(), "");
    write_file(dir / (name + ".partial"), want.back().substr(0, want.back().find('\n') + 1));
    fs::remove(dir / name);
  }
  write_file(dir / "manifest.json.partial", manifest);
  fs::remove(dir / "manifest.json");
  EXPECT_NE(run(o).find("resuming after 1 of 2 traces"), std::string::npos);
  for (std::size_t i = 0; i < names.size(); ++i) EXPECT_EQ(read(dir / names[i]), want[i]);
}

class StoredHiddenStates : public Signals {
 protected:
  void SetUp() override {
    FakeRunSpec spec;
    spec.split = "train";
    f_ = write_fake_traces("engine_signals_train", spec);
  }
  SignalsOptions hidden(const std::string& out, const std::string& at) {
    SignalsOptions o = options(out);
    o.extractors = {};
    o.hidden_layers = {2, 1};
    o.hidden_at = at;
    return o;
  }
};

TEST_F(StoredHiddenStates, AreThoseOfTheTokenBeforeEachCheckpoint) {
  const auto o = hidden("hidden", "after_cue:deer");
  run(o);
  // The cue is output token 7, which the main sequence holds at 3 + 7.
  EXPECT_EQ(read(o.out_dir / "hidden/index.jsonl"),
            "{\"query_id\":0,\"seed\":7,\"checkpoint_kind\":\"cue\",\"positions\":[8],"
            "\"exit_positions\":[7],\"first_row\":0,\"width\":64}\n"
            "{\"query_id\":4,\"seed\":7,\"checkpoint_kind\":\"cue\",\"positions\":[],"
            "\"first_row\":1,\"width\":64}\n");
  CausalLm model(nanoinfer::model::load_model(f_.model), 64);
  model.keep_hidden(std::vector<int>{1, 2});
  KvCache cache(model.config(), {.capacity = 64});
  std::vector<std::int32_t> ids = f_.prompts[0];
  ids.insert(ids.end(), f_.outputs[0].begin(), f_.outputs[0].begin() + 8);
  for (int i = 0; i < 11; ++i) {
    model.forward(cache, cache.main(0), std::span(ids).subspan(i, 1), i);
  }
  for (const int layer : {1, 2}) {
    std::string want(64 * sizeof(Bf16), '\0');
    ASSERT_EQ(cudaMemcpy(want.data(), model.hidden(layer), want.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(read(o.out_dir / ("hidden/" + std::to_string(layer) + ".bf16.bin")), want) << layer;
  }
}

TEST_F(StoredHiddenStates, HaveOneRowPerCheckpointInOrder) {
  const auto all = hidden("all", "every_token"), steps = hidden("steps", "step");
  run(all);
  run(steps);
  const std::string every = read(all.out_dir / "hidden/1.bf16.bin");
  ASSERT_EQ(every.size(), (33u + 2u) * 128);
  std::string want;
  for (const int position : {2, 5, 20, 30}) want += every.substr((position - 1) * 128, 128);
  EXPECT_EQ(read(steps.out_dir / "hidden/1.bf16.bin"), want);
}

TEST_F(StoredHiddenStates, AreRefusedOnATestSplitAndForLayersTheModelLacks) {
  auto o = hidden("refused", "step");
  o.hidden_layers = {3};
  EXPECT_NE(error_of(o).find("hidden states 0 to 2"), std::string::npos);
  o = hidden("refused", "");
  EXPECT_NE(error_of(o).find("both layers and checkpoints"), std::string::npos);
  f_ = write_fake_traces("engine_signals_test_split");
  EXPECT_NE(error_of(hidden("refused", "step")).find("only for a dev or train split"),
            std::string::npos);
  EXPECT_FALSE(fs::exists(dir_ / "refused"));
}

TEST_F(Signals, RefusesWhatItCannotComputeBeforeWritingAnything) {
  auto o = options("refused");
  o.extractors = {"eat@0"};
  EXPECT_NE(error_of(o).find("no extractor 'eat@0'"), std::string::npos);
  o.extractors = {"probe_answer@3", "probe_answer@3"};
  EXPECT_NE(error_of(o).find("twice"), std::string::npos);
  o.extractors = {};
  EXPECT_NE(error_of(o).find("nothing to compute"), std::string::npos);
  f_ = write_fake_traces("engine_signals_no_seed", {}, std::nullopt);
  EXPECT_NE(error_of(options("refused")).find("the traces have no seed"), std::string::npos);
  o = options("refused");
  o.batch = 17;
  EXPECT_NE(error_of(o).find("1 to 16"), std::string::npos);
  EXPECT_FALSE(fs::exists(dir_ / "refused"));
}

}  // namespace
