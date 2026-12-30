#include "nanoinfer/signals/extractor.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "nanoinfer/kernels/kernel.h"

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
                                                    std::span<const runtime::Fork> forks) {
  auto out = runtime::decode_side_branches(model_, cache_, main_, spec_, kind, forks, batch_);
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

const ExtractorRegistry& builtin_extractors() {
  static const ExtractorRegistry registry = {
      {"next_token_entropy@1",
       [](const io::RunSpec&) { return std::make_unique<NextTokenEntropy>(); }},
  };
  return registry;
}

}  // namespace nanoinfer::signals
