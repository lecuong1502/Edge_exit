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
#include <optional>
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

  // One side branch per fork that runs a probe prompt of the run spec and decodes nothing: the
  // entropy, in nats, of the next token at `temperature` (runtime::side_branch_entropies()), added
  // to the cost.
  std::vector<float> entropy_after(std::span<const runtime::Fork> forks, float temperature);

  const ProbeCost& cost() const { return cost_; }

 private:
  void pay(std::int64_t inserted, std::int64_t decoded);

  model::CausalLm& model_;
  runtime::KvCache& cache_;
  const io::RunSpec& spec_;
  const runtime::MainSequence& main_;
  std::span<const float> next_token_entropy_;
  int batch_;
  ProbeCost cost_;
};

// The side branches an extractor runs: the kind they decode as, or none if they only run a probe
// prompt (TraceProbe::entropy_after()), and the variant of the inserted string.
struct BranchUse {
  std::optional<io::BranchKind> kind;
  std::uint32_t variant = 0;
};

class SignalExtractor {
 public:
  virtual ~SignalExtractor() = default;
  virtual CheckpointRule checkpoints() const = 0;
  virtual bool reads_next_token_entropy() const { return false; }
  // Every kind of side branch it may run, so that the pass can size the KV cache and check the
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
// itself is dynasor().
std::unique_ptr<SignalExtractor> answer_stability(const io::RunSpec& spec, std::int64_t n);

// EAT, entropy after </think>: X. Wang, J. McInerney, L. Wang, N. Kallus, Entropy After </Think>
// for Reasoning Model Early Exiting, arXiv:2509.26522. At each step boundary, a side branch runs
// the probe prompt "eat.prefix" (</think> and an answer prefix), and the value is the entropy of
// the next token over the full vocabulary. The rule is exitrules::EmaVariance.
//
// Reimplemented from the paper and its reference code (xidulu/EAT at 93a46f7), none of it copied.
// The paper gives neither a temperature nor a unit. Both are the code's, so that its thresholds
// keep their scale: temperature 0.6, since it reads the scores that sampling at 0.6 has already
// divided, and bits. docs/SPEC.md §7 lists the deviations. Throws std::invalid_argument if the run
// spec has no such prompt.
std::unique_ptr<SignalExtractor> entropy_after_think(const io::RunSpec& spec);

// DEER: C. Yang, Q. Si et al., Dynamic Early Exit in Reasoning Models, arXiv:2504.15895. Before
// each "Wait", a side branch runs the answer inducer "deer.inducer" and decodes a greedy trial
// answer of at most 20 tokens, which ends at a stop string of the code ("deer.trial_answer"). The
// value is the mean probability of its tokens after the first. The rule is exitrules::Threshold.
//
// Reimplemented from the paper and its reference code (iie-ycx/DEER at c9dd19f, MIT,
// vllm-deer.py), none of it copied but the strings. The two disagree, so there are two versions:
// - kCode, the script's defaults for R1-Distill models: the arithmetic mean, and only the first 10
//   cues of a trace (--max_judge_steps);
// - kPaper: the geometric mean (Eq. 4), at every cue (Alg. 1).
// docs/SPEC.md §7 lists the deviations; the largest is that the script samples the trial answer at
// temperature 1, where the paper decodes greedily. Throws std::invalid_argument if the run spec
// lacks the cue set, the stop strings, or the prompt.
enum class DeerVersion { kCode, kPaper };
std::unique_ptr<SignalExtractor> trial_answer_confidence(const io::RunSpec& spec,
                                                         DeerVersion version);

// Dynasor-CoT: Y. Fu, J. Chen, Y. Zhuang, Z. Fu, I. Stoica, H. Zhang, Reasoning Without
// Self-Doubt: More Efficient Chain-of-Thought Through Certainty Probing, ICLR 2025 Workshop
// FM-Wild, and Y. Fu et al., Efficiently Scaling LLM Reasoning Programs with Certaindex,
// arXiv:2412.20993. After every `n` output tokens, a side branch runs the prompt "dynasor.probe"
// and decodes a sampled probe of at most 20 tokens (temperature 0.6, top-p 0.95). The value is the
// tokens in the box, or none if the probe's text holds a hesitation word ("dynasor.hesitation"),
// before or after the box closes. So the box does not end a probe, but a hesitation word does. The
// rule is exitrules::KIdentical.
//
// Reimplemented from the reference code (hao-ai-lab/Dynasor at 0d2f1b9, MIT, dynasor/core/cot.py),
// none of it copied but the strings. docs/SPEC.md §7 lists the deviations. Throws
// std::invalid_argument if the run spec lacks the brace tokens, the words, or the prompt.
std::unique_ptr<SignalExtractor> dynasor(const io::RunSpec& spec, std::int64_t n);

// The extractors of the engine:
// - eat@1: entropy_after_think();
// - deer@1 and deer_paper@1: trial_answer_confidence(), as in the code and as in the paper;
// - dynasor@1: dynasor() after every 64 tokens, the code's interval but for its most
//   aggressive level (32);
// - answer_stability@1: answer_stability() after every 64 tokens, Dynasor's interval;
// - next_token_entropy@1: the entropy of the model's next token at every token, for analysis. It is
//   no method's signal.
const ExtractorRegistry& builtin_extractors();

}  // namespace nanoinfer::signals
