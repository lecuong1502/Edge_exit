#include "nanoinfer/signals/extractor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/signals/boxed_answer.h"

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
    const auto inserted = static_cast<std::int64_t>(
        runtime::inserted_strings(spec_, kind).at(forks[i].variant).size());
    // The last token is chosen but never run.
    const auto decoded = static_cast<std::int64_t>(out[i].output_ids.size()) - 1;
    cost_.tokens += inserted + decoded;
    cost_.forwards += (inserted + kernels::kMaxRows - 1) / kernels::kMaxRows + decoded;
  }
  return out;
}

std::unique_ptr<SignalExtractor> answer_stability(const io::RunSpec& spec, std::int64_t n) {
  if (!spec.brace_tokens) {
    throw std::invalid_argument(
        "the run spec has no brace_tokens, which tell where an answer ends; build a new one with "
        "`python -m edgeexit.runspec build --out <dir>` and pass it with --spec");
  }
  const auto& names = spec.probe_prompt_names;
  const auto prompt = std::ranges::find(names, "dynasor.probe");  // It ends in "\\boxed{".
  if (prompt == names.end()) {
    throw std::invalid_argument("the run spec has no probe prompt 'dynasor.probe'");
  }
  return std::make_unique<AnswerStability>(*spec.brace_tokens,
                                           static_cast<std::uint32_t>(prompt - names.begin()), n);
}

const ExtractorRegistry& builtin_extractors() {
  static const ExtractorRegistry registry = {
      {"answer_stability@1", [](const io::RunSpec& spec) { return answer_stability(spec, 64); }},
      {"next_token_entropy@1",
       [](const io::RunSpec&) { return std::make_unique<NextTokenEntropy>(); }},
  };
  return registry;
}

}  // namespace nanoinfer::signals
