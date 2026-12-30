#include "exitrules/rules.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace exitrules {

namespace {

void require(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument(what);
}

// For rules whose decision depends on the current checkpoint alone.
class Stateless : public StoppingRule {
 public:
  void reset() override {}
};

class NeverRule final : public Stateless {
 public:
  explicit NeverRule(const Never&) {}
  bool should_exit(const Checkpoint&) override { return false; }
};

class BudgetRule final : public Stateless {
 public:
  explicit BudgetRule(const Budget& p) : p_(p) {
    require(p.tokens >= 1, "budget: tokens must be at least 1");
  }
  bool should_exit(const Checkpoint& c) override { return c.position >= p_.tokens; }

 private:
  Budget p_;
};

class KIdenticalRule final : public StoppingRule {
 public:
  explicit KIdenticalRule(const KIdentical& p) : p_(p) {
    require(p.k >= 1, "k_identical: k must be at least 1");
  }
  void reset() override { run_ = 0; }
  bool should_exit(const Checkpoint& c) override {
    if (c.answer.empty()) {
      run_ = 0;
      return false;
    }
    if (run_ > 0 && std::ranges::equal(c.answer, last_)) {
      ++run_;
    } else {
      last_.assign(c.answer.begin(), c.answer.end());
      run_ = 1;
    }
    return run_ >= p_.k;
  }

 private:
  KIdentical p_;
  std::vector<std::int32_t> last_;
  std::int64_t run_ = 0;  // How many answers in a row equal last_, up to now.
};

class ThresholdRule final : public Stateless {
 public:
  explicit ThresholdRule(const Threshold& p) : p_(p) {
    require(std::isfinite(p.threshold), "threshold: threshold must be finite");
  }
  bool should_exit(const Checkpoint& c) override { return double{c.score} > p_.threshold; }

 private:
  Threshold p_;
};

class EmaVarianceRule final : public StoppingRule {
 public:
  explicit EmaVarianceRule(const EmaVariance& p) : p_(p) {
    // Also refuses an alpha so small that 1 - alpha rounds to 1.
    require(1.0 - p.alpha < 1.0 && p.alpha <= 1, "ema_variance: alpha must be in (0, 1]");
    require(p.delta > 0 && std::isfinite(p.delta), "ema_variance: delta must be positive");
    require(p.warmup >= 0, "ema_variance: warmup must not be negative");
  }
  void reset() override {
    mean_ = variance_ = 0.0;
    decay_ = 1.0;
    seen_ = 0;
  }
  bool should_exit(const Checkpoint& c) override {
    const double x = c.score;
    const double keep = 1.0 - p_.alpha;
    if (seen_ == 0 && p_.from_first) {
      mean_ = x;  // And the variance stays 0.
    } else {
      mean_ = keep * mean_ + p_.alpha * x;
      const double deviation = x - mean_;
      variance_ = keep * variance_ + p_.alpha * (deviation * deviation);
    }
    decay_ *= keep;
    ++seen_;
    const double variance = p_.debias ? variance_ / (1.0 - decay_) : variance_;
    return seen_ > p_.warmup && variance < p_.delta;
  }

 private:
  EmaVariance p_;
  double mean_ = 0.0;
  double variance_ = 0.0;
  double decay_ = 1.0;  // (1 - alpha)^n, by multiplication: pow() may differ between machines.
  std::int64_t seen_ = 0;
};

class ConformalRule final : public Stateless {
 public:
  explicit ConformalRule(const Conformal& p) : p_(p) {
    require(std::isfinite(p.max_nonconformity), "conformal: max_nonconformity must be finite");
  }
  bool should_exit(const Checkpoint& c) override {
    return 1.0 - double{c.score} <= p_.max_nonconformity;
  }

 private:
  Conformal p_;
};

// What each rule is called, what it reads, and which class runs it.
template <class Params>
struct Traits;
template <>
struct Traits<Never> {
  static constexpr std::string_view kName = "never";
  static constexpr SignalType kSignal = SignalType::kNone;
  using Rule = NeverRule;
};
template <>
struct Traits<Budget> {
  static constexpr std::string_view kName = "budget";
  static constexpr SignalType kSignal = SignalType::kNone;
  using Rule = BudgetRule;
};
template <>
struct Traits<KIdentical> {
  static constexpr std::string_view kName = "k_identical";
  static constexpr SignalType kSignal = SignalType::kAnswer;
  using Rule = KIdenticalRule;
};
template <>
struct Traits<Threshold> {
  static constexpr std::string_view kName = "threshold";
  static constexpr SignalType kSignal = SignalType::kScore;
  using Rule = ThresholdRule;
};
template <>
struct Traits<EmaVariance> {
  static constexpr std::string_view kName = "ema_variance";
  static constexpr SignalType kSignal = SignalType::kScore;
  using Rule = EmaVarianceRule;
};
template <>
struct Traits<Conformal> {
  static constexpr std::string_view kName = "conformal";
  static constexpr SignalType kSignal = SignalType::kScore;
  using Rule = ConformalRule;
};

}  // namespace

std::string_view rule_name(const RuleParams& params) {
  return std::visit([]<class P>(const P&) { return Traits<P>::kName; }, params);
}

SignalType signal_type(const RuleParams& params) {
  return std::visit([]<class P>(const P&) { return Traits<P>::kSignal; }, params);
}

std::unique_ptr<StoppingRule> make_rule(const RuleParams& params) {
  return std::visit(
      []<class P>(const P& p) -> std::unique_ptr<StoppingRule> {
        return std::make_unique<typename Traits<P>::Rule>(p);
      },
      params);
}

}  // namespace exitrules
