#pragma once

// Stopping rules (docs/SPEC.md §7): the only implementation, linked by online runs and by
// edgeexit-replay (ADR-0004). Pure C++, no CUDA.
//
// A rule sees the checkpoints of one trace in order and says at each whether to exit. It depends on
// nothing but those checkpoints, so an online run and a replay that show it the same ones decide
// the same. Arithmetic is in double, from float scores, with no libm call whose result could differ
// between machines.
//
// The rules are written from the papers below, and from their code where a rule says so. The
// numbers are those of docs/RESEARCH_PLAN.md; docs/research/core-papers.md has the details, and
// docs/SPEC.md §8 the methods that have passed their fidelity check.
//   [2]  C. Yang, Q. Si et al. Dynamic Early Exit in Reasoning Models. arXiv:2504.15895.
//   [9]  Y. Fu, J. Chen, Y. Zhuang, Z. Fu, I. Stoica, H. Zhang. Reasoning Without Self-Doubt: More
//        Efficient Chain-of-Thought Through Certainty Probing. ICLR 2025 Workshop FM-Wild.
//   [10] Y. Fu et al. Efficiently Scaling LLM Reasoning Programs with Certaindex. arXiv:2412.20993.
//   [11] X. Wang, J. McInerney, L. Wang, N. Kallus. Entropy After </Think> for Reasoning Model
//   Early
//        Exiting. arXiv:2509.26522.
//   [12] A. Zhang et al. Reasoning Models Know When They're Right: Probing Hidden States for
//        Self-Verification. arXiv:2504.05419.
//   [13] Ö. F. Akgül, Y. H. Kalaycı, R. Kannan, W. Neiswanger, V. Prasanna. LYNX: Learning Dynamic
//        Exits for Confidence-Controlled Reasoning. arXiv:2512.05325.
//   [14] X. Wang, X. Liu, M. Pei, C. Xiao. ROM: Real-time Overthinking Mitigation via Streaming
//        Detection and Intervention. arXiv:2603.22016.
//   [19] N. Muennighoff et al. s1: Simple test-time scaling. arXiv:2501.19393.

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <variant>

namespace exitrules {

// One checkpoint of a trace, with its signal. Positions count output tokens: position p stands
// after the first p of them.
struct Checkpoint {
  std::int64_t position = 0;
  // How many output tokens are kept if the rule exits here. Most methods exit where they decide,
  // but ROM goes back to the last sentence boundary, and LYNX drops the cue token it has just
  // scored.
  std::int64_t exit_position = 0;
  float score = 0.0f;                    // For rules that read a score.
  std::span<const std::int32_t> answer;  // For rules that read a trial answer, in token IDs.
};

// What a rule reads at a checkpoint. A rule that reads nothing needs no extractor, and every output
// token is a checkpoint.
enum class SignalType { kNone, kScore, kAnswer };

// Never exits: full CoT.
struct Never {};

// Exits after `tokens` output tokens (budget forcing [19]).
struct Budget {
  std::int64_t tokens = 0;
};

// Exits when the last `k` trial answers are equal, compared as token IDs (ADR-0006), and not empty:
// answer stability, and the rule in the Dynasor code [9][10]. An empty answer breaks the run. An
// extractor stores one for a probe that gave no usable answer, such as one with a hesitation word.
// The Dynasor paper differs: it exits when a large enough fraction of the last w answers equal the
// current one, and leaves out answers with hesitation words. We follow the code, whose effort
// levels are the defaults of docs/SPEC.md §7.
struct KIdentical {
  std::int64_t k = 0;
};

// Exits when score > threshold: DEER [2], the linear probe [12], ROM [14].
struct Threshold {
  double threshold = 0.0;
};

// Exits when the exponential moving variance V of the score is below `delta`: EAT [11], Alg. 1.
//   M_n = (1 - alpha) M_{n-1} + alpha x_n
//   V_n = (1 - alpha) V_{n-1} + alpha (x_n - M_n)^2
// Paper: from_first = false, debias = true, warmup = 0.
// Code (xidulu/EAT at 93a46f7): from_first = true, debias = false, and warmup = 26, which is its
// min_distance = 25 counted after the first checkpoint. Deviation: the code reports the checkpoint
// before the one whose variance met the bound; this rule exits at the one that met it.
struct EmaVariance {
  double alpha = 0.0;
  double delta = 0.0;
  bool from_first = false;  // M_1 = x_1 and V_1 = 0, instead of M_0 = V_0 = 0.
  bool debias = false;      // Compares V_n / (1 - (1 - alpha)^n).
  std::int64_t warmup = 0;  // Never exits at this many first checkpoints.
};

// Exits when 1 - score <= max_nonconformity: LYNX [13]. The bound is the conformal quantile
// q(delta), found on the calibration set when the probe is trained.
struct Conformal {
  double max_nonconformity = 0.0;
};

using RuleParams = std::variant<Never, Budget, KIdentical, Threshold, EmaVariance, Conformal>;

// Such as "ema_variance": how sweeps and decisions name the rule.
std::string_view rule_name(const RuleParams& params);
SignalType signal_type(const RuleParams& params);

class StoppingRule {
 public:
  virtual ~StoppingRule() = default;
  // Forgets the trace seen so far. A new rule needs no reset.
  virtual void reset() = 0;
  // Whether to exit at `checkpoint`, the next one of the trace. After an exit, reset() comes first.
  virtual bool should_exit(const Checkpoint& checkpoint) = 0;
};

// Throws std::invalid_argument, naming the parameter, if one is out of range.
std::unique_ptr<StoppingRule> make_rule(const RuleParams& params);

}  // namespace exitrules
