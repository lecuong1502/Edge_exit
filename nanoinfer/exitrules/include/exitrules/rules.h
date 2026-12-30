#pragma once

// Stopping rules (docs/SPEC.md §7): the only implementation, linked by online runs and by
// edgeexit-replay (ADR-0004). Pure C++, no CUDA.
//
// A rule sees the checkpoints of one trace in order and says at each whether to exit. It depends on
// nothing but those checkpoints, so an online run and a replay that show it the same ones decide
// the same. Arithmetic is in double, from float scores, with no libm call whose result could differ
// between machines.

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
  // How many output tokens are kept if the rule exits here. Most methods exit where they decide;
  // ROM goes back to the last sentence boundary, so this can be less than `position`.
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
// min_distance = 25 counted after the first checkpoint.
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
