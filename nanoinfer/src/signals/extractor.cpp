#include "nanoinfer/signals/extractor.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/signals/boxed_answer.h"
#include "nanoinfer/signals/stop_strings.h"
#include "nanoinfer/signals/trial_confidence.h"

namespace nanoinfer::signals {

namespace {

class NextTokenEntropy : public SignalExtractor {
 public:
  CheckpointRule checkpoints() const override { return {.kind = CheckpointKind::kEveryToken}; }
  bool reads_next_token_entropy() const override { return true; }
  std::vector<SignalValue> extract(TraceProbe& probe,
                                   std::span<const Checkpoint> checkpoints) override {
    std::vector<SignalValue> out;
    for (const Checkpoint& c : checkpoints) out.emplace_back(probe.next_token_entropy(c.position));
    return out;
  }
};

class AnswerStability : public SignalExtractor {
 public:
  AnswerStability(io::BraceTokens braces, std::uint32_t prompt, std::int64_t n)
      : braces_(std::move(braces)), prompt_(prompt), n_(n) {}
  CheckpointRule checkpoints() const override { return {.kind = CheckpointKind::kEveryN, .n = n_}; }
  std::vector<BranchUse> side_branches() const override {
    return {{io::BranchKind::kTrialAnswer, prompt_}};
  }
  std::vector<SignalValue> extract(TraceProbe& probe,
                                   std::span<const Checkpoint> checkpoints) override {
    std::vector<runtime::Fork> forks;
    for (const Checkpoint& c : checkpoints) {
      forks.push_back({.position = c.position, .variant = prompt_});
    }
    const auto closed = [this](std::span<const std::int32_t> ids) {
      return box_end(braces_, ids).has_value();
    };
    std::vector<SignalValue> out;
    for (const auto& g : probe.decode(io::BranchKind::kTrialAnswer, forks, closed)) {
      out.emplace_back(boxed_answer(braces_, g.output_ids));
    }
    return out;
  }

 private:
  io::BraceTokens braces_;
  std::uint32_t prompt_;  // Its variant.
  std::int64_t n_;
};

class EntropyAfterThink : public SignalExtractor {
 public:
  explicit EntropyAfterThink(std::uint32_t prompt) : prompt_(prompt) {}
  CheckpointRule checkpoints() const override { return {.kind = CheckpointKind::kStep}; }
  std::vector<BranchUse> side_branches() const override {
    return {{.kind = std::nullopt, .variant = prompt_}};
  }
  std::vector<SignalValue> extract(TraceProbe& probe,
                                   std::span<const Checkpoint> checkpoints) override {
    std::vector<runtime::Fork> forks;
    for (const Checkpoint& c : checkpoints) {
      forks.push_back({.position = c.position, .variant = prompt_});
    }
    std::vector<SignalValue> out;
    for (const float nats : probe.entropy_after(forks, /*temperature=*/0.6f)) {
      out.emplace_back(static_cast<float>(nats / std::numbers::ln2));  // Bits.
    }
    return out;
  }

 private:
  std::uint32_t prompt_;  // Its variant.
};

class TrialAnswerConfidence : public SignalExtractor {
 public:
  TrialAnswerConfidence(io::StopTable stop, std::uint32_t inducer, DeerVersion version)
      : stop_(std::move(stop)), inducer_(inducer), version_(version) {}
  CheckpointRule checkpoints() const override {
    CheckpointRule rule{.kind = CheckpointKind::kCue, .cue_set = "deer"};
    if (version_ == DeerVersion::kCode) rule.limit = 10;
    return rule;
  }
  std::vector<BranchUse> side_branches() const override {
    return {{io::BranchKind::kTrialAnswer, inducer_}};
  }
  std::vector<SignalValue> extract(TraceProbe& probe,
                                   std::span<const Checkpoint> checkpoints) override {
    std::vector<runtime::Fork> forks;
    for (const Checkpoint& c : checkpoints) {
      forks.push_back({.position = c.position, .variant = inducer_});
    }
    const auto ended = [this](std::span<const std::int32_t> ids) { return stops(stop_, ids); };
    const Mean mean = version_ == DeerVersion::kCode ? Mean::kArithmetic : Mean::kGeometric;
    std::vector<SignalValue> out;
    for (const auto& g : probe.decode(io::BranchKind::kTrialAnswer, forks, ended)) {
      // The tokens are greedy, so each one's probability is the largest.
      out.emplace_back(trial_confidence(g.sampled_logprobs, mean));
    }
    return out;
  }

 private:
  io::StopTable stop_;
  std::uint32_t inducer_;  // Its variant.
  DeerVersion version_;
};

class Dynasor : public SignalExtractor {
 public:
  Dynasor(io::BraceTokens braces, io::StopTable hesitation, std::uint32_t prompt, std::int64_t n)
      : braces_(std::move(braces)), hesitation_(std::move(hesitation)), prompt_(prompt), n_(n) {}
  CheckpointRule checkpoints() const override { return {.kind = CheckpointKind::kEveryN, .n = n_}; }
  std::vector<BranchUse> side_branches() const override {
    return {{io::BranchKind::kProbe, prompt_}};
  }
  std::vector<SignalValue> extract(TraceProbe& probe,
                                   std::span<const Checkpoint> checkpoints) override {
    std::vector<runtime::Fork> forks;
    for (const Checkpoint& c : checkpoints) {
      forks.push_back({.position = c.position, .variant = prompt_});
    }
    const auto hesitates = [this](std::span<const std::int32_t> ids) {
      return stops(hesitation_, ids);
    };
    std::vector<SignalValue> out;
    for (const auto& g : probe.decode(io::BranchKind::kProbe, forks, hesitates)) {
      out.emplace_back(hesitates(g.output_ids) ? std::vector<std::int32_t>{}
                                               : boxed_answer(braces_, g.output_ids));
    }
    return out;
  }

 private:
  io::BraceTokens braces_;
  io::StopTable hesitation_;
  std::uint32_t prompt_;  // Its variant.
  std::int64_t n_;
};

// The variant of the probe prompt with this name.
std::uint32_t prompt_variant(const io::RunSpec& spec, std::string_view name) {
  const auto& names = spec.probe_prompt_names;
  const auto it = std::ranges::find(names, name);
  if (it == names.end()) {
    throw std::invalid_argument("the run spec has no probe prompt '" + std::string(name) + "'");
  }
  return static_cast<std::uint32_t>(it - names.begin());
}

const io::BraceTokens& brace_tokens(const io::RunSpec& spec) {
  if (!spec.brace_tokens) {
    throw std::invalid_argument(
        "the run spec has no brace_tokens, which tell where an answer ends; build a new one with "
        "`python -m edgeexit.runspec build --out <dir>` and pass it with --spec");
  }
  return *spec.brace_tokens;
}

const io::StopTable& stop_table(const io::RunSpec& spec, const std::string& name) {
  const auto it = spec.stop_strings.find(name);
  if (it == spec.stop_strings.end()) {
    throw std::invalid_argument("the run spec has no stop_strings '" + name +
                                "', which tell where a side branch ends; build a new one with "
                                "`python -m edgeexit.runspec build --out <dir>` and pass it with "
                                "--spec");
  }
  return it->second;
}

}  // namespace

float TraceProbe::next_token_entropy(std::int64_t position) const {
  if (position < 0 || position >= static_cast<std::int64_t>(next_token_entropy_.size()) ||
      std::isnan(next_token_entropy_[position])) {
    throw std::logic_error("the entropy at position " + std::to_string(position) +
                           " was not computed; see reads_next_token_entropy()");
  }
  return next_token_entropy_[position];
}

std::vector<runtime::Generation> TraceProbe::decode(io::BranchKind kind,
                                                    std::span<const runtime::Fork> forks,
                                                    const runtime::StopCondition& stop) {
  auto out = runtime::decode_side_branches(model_, cache_, main_, spec_, kind, forks, batch_, stop);
  for (std::size_t i = 0; i < forks.size(); ++i) {
    // The last token is chosen but never run.
    pay(std::ssize(runtime::inserted_strings(spec_, kind).at(forks[i].variant)),
        std::ssize(out[i].output_ids) - 1);
  }
  return out;
}

std::vector<float> TraceProbe::entropy_after(std::span<const runtime::Fork> forks,
                                             float temperature) {
  auto out = runtime::side_branch_entropies(model_, cache_, main_, spec_.probe_prompts, forks,
                                            temperature);
  for (const runtime::Fork& f : forks) pay(std::ssize(spec_.probe_prompts.at(f.variant)), 0);
  return out;
}

void TraceProbe::pay(std::int64_t inserted, std::int64_t decoded) {
  cost_.tokens += inserted + decoded;
  cost_.forwards += (inserted + kernels::kMaxRows - 1) / kernels::kMaxRows + decoded;
}

std::unique_ptr<SignalExtractor> answer_stability(const io::RunSpec& spec, std::int64_t n) {
  // The prompt ends in "\\boxed{".
  return std::make_unique<AnswerStability>(brace_tokens(spec),
                                           prompt_variant(spec, "dynasor.probe"), n);
}

std::unique_ptr<SignalExtractor> entropy_after_think(const io::RunSpec& spec) {
  return std::make_unique<EntropyAfterThink>(prompt_variant(spec, "eat.prefix"));
}

std::unique_ptr<SignalExtractor> trial_answer_confidence(const io::RunSpec& spec,
                                                         DeerVersion version) {
  const bool gpqa = spec.benchmark.starts_with("gpqa");
  return std::make_unique<TrialAnswerConfidence>(
      stop_table(spec, "deer.trial_answer"),
      prompt_variant(spec, gpqa ? "deer.inducer_gpqa" : "deer.inducer"), version);
}

std::unique_ptr<SignalExtractor> dynasor(const io::RunSpec& spec, std::int64_t n) {
  return std::make_unique<Dynasor>(brace_tokens(spec), stop_table(spec, "dynasor.hesitation"),
                                   prompt_variant(spec, "dynasor.probe"), n);
}

const ExtractorRegistry& builtin_extractors() {
  static const ExtractorRegistry registry = {
      {"answer_stability@1", [](const io::RunSpec& spec) { return answer_stability(spec, 64); }},
      {"deer@1",
       [](const io::RunSpec& spec) { return trial_answer_confidence(spec, DeerVersion::kCode); }},
      {"deer_paper@1",
       [](const io::RunSpec& spec) { return trial_answer_confidence(spec, DeerVersion::kPaper); }},
      {"dynasor@1", [](const io::RunSpec& spec) { return dynasor(spec, 64); }},
      {"eat@1", entropy_after_think},
      {"next_token_entropy@1",
       [](const io::RunSpec&) { return std::make_unique<NextTokenEntropy>(); }},
  };
  return registry;
}

}  // namespace nanoinfer::signals
