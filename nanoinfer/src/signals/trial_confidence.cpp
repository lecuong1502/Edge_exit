#include "nanoinfer/signals/trial_confidence.h"

#include <cmath>

namespace nanoinfer::signals {

bool stops(const io::StopTable& table, std::span<const std::int32_t> ids) {
  std::int32_t state = 0;
  for (const std::int32_t id : ids) {
    const auto row = table.next.find(id);
    state = row == table.next.end() ? 0 : row->second[static_cast<std::size_t>(state)];
    if (state < 0) return true;
  }
  return false;
}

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
