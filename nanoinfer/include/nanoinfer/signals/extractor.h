#pragma once

// Signal extractors, and the registry that names them (docs/SPEC.md §6.4, §7).
//
// An extractor says where its checkpoints go and computes one value at each. It runs the model only
// through a TraceProbe, which counts what its probes cost. It must give the same bits however many
// checkpoints one call has: the signal pass asks for all of a trace's at once, and an online run
// for one at a time.
//
// To add a method: write its extractor in nanoinfer/src/signals/, cite its paper there (title,
// authors, arXiv ID), and add it to builtin_extractors(). A change that changes a value needs a new
// version.

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "nanoinfer/io/run_spec.h"
#include "nanoinfer/runtime/side_branches.h"
#include "nanoinfer/signals/checkpoints.h"
#include "nanoinfer/signals/signal_file.h"

namespace nanoinfer::signals {

// What an extractor may ask of the model about one trace.
class TraceProbe {
 public:
  // `next_token_entropy` is indexed by position, and need only hold the checkpoints of extractors
  // that read it. The main sequence must hold the trace up to the last checkpoint.
  TraceProbe(model::CausalLm& model, runtime::KvCache& cache, const io::RunSpec& spec,
             const runtime::MainSequence& main, std::span<const float> next_token_entropy,
             int batch)
      : model_(model),
        cache_(cache),
        spec_(spec),
        main_(main),
        next_token_entropy_(next_token_entropy),
        batch_(batch) {}

  // The entropy, in nats, of the model's distribution (temperature 1) for the token after the
  // first `position` output tokens. No side branch: the main sequence computes these logits
  // anyway. Only for an extractor whose reads_next_token_entropy() is true.
  float next_token_entropy(std::int64_t position) const;

  // One side branch per fork (runtime/side_branches.h), added to the cost.
  std::vector<runtime::Generation> decode(io::BranchKind kind, std::span<const runtime::Fork> forks,
                                          const runtime::StopCondition& stop = {});

  const ProbeCost& cost() const { return cost_; }

 private:
  model::CausalLm& model_;
  runtime::KvCache& cache_;
  const io::RunSpec& spec_;
  const runtime::MainSequence& main_;
  std::span<const float> next_token_entropy_;
  int batch_;
  ProbeCost cost_;
};

// The side branches an extractor decodes: their kind, and the variant of the inserted string.
struct BranchUse {
  io::BranchKind kind = io::BranchKind::kProbe;
  std::uint32_t variant = 0;
};

class SignalExtractor {
 public:
  virtual ~SignalExtractor() = default;
  virtual CheckpointRule checkpoints() const = 0;
  virtual bool reads_next_token_entropy() const { return false; }
  // Every kind of side branch it may decode, so that the pass can size the KV cache and check the
  // traces before it runs.
  virtual std::vector<BranchUse> side_branches() const { return {}; }
  // One value per checkpoint, in order, all scores or all trial answers.
  virtual std::vector<SignalValue> extract(TraceProbe& probe,
                                           std::span<const Checkpoint> checkpoints) = 0;
};

// By name@version, which names the extractor's file: letters, digits, '_', '-', and '.'.
using ExtractorRegistry =
    std::map<std::string, std::function<std::unique_ptr<SignalExtractor>(const io::RunSpec&)>>;

// Answer stability, the simple baseline of docs/SPEC.md §7 (issue #25), after every `n` output
// tokens: a greedy trial answer after Dynasor's probe prompt, as the tokens in the box
// (signals/boxed_answer.h). A probe stops where the box closes; one that does not close it within
// the kind's token limit gives no usable answer. Throws std::invalid_argument if the run spec has
// no brace tokens or no such prompt.
//
// The prompt and the idea of comparing successive answers are from Dynasor-CoT: Y. Fu et al.,
// Efficiently Scaling LLM Reasoning Programs with Certaindex, arXiv:2412.20993. What makes this
// baseline simpler: its probes are greedy, and it does not look for hesitation words. Dynasor-CoT
// itself is issue #28.
std::unique_ptr<SignalExtractor> answer_stability(const io::RunSpec& spec, std::int64_t n);

// The extractors of the engine:
// - answer_stability@1: answer_stability() after every 64 tokens, Dynasor's interval;
// - next_token_entropy@1: the entropy of the model's next token at every token, for analysis. It is
//   no method's signal.
const ExtractorRegistry& builtin_extractors();

}  // namespace nanoinfer::signals
