#include "nanoinfer/signals/trial_confidence.h"

#include <cmath>

namespace nanoinfer::signals {

float trial_confidence(std::span<const float> logprobs, Mean mean) {
  if (logprobs.size() < 2) return 0.0f;
  double sum = 0.0;
  for (const float l : logprobs.subspan(1)) {
    sum += mean == Mean::kArithmetic ? std::exp(double{l}) : double{l};
  }
  sum /= static_cast<double>(logprobs.size() - 1);
  return static_cast<float>(mean == Mean::kArithmetic ? sum : std::exp(sum));
}

}  // namespace nanoinfer::signals
