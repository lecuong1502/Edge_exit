#include "nanoinfer/signals/boxed_answer.h"

namespace nanoinfer::signals {

std::optional<std::size_t> box_end(const io::BraceTokens& braces,
                                   std::span<const std::int32_t> ids) {
  std::int64_t depth = 0;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const auto brace = braces.find(ids[i]);
    if (brace == braces.end()) continue;
    if (depth + brace->second.low < 0) return i + 1;
    depth += brace->second.net;
  }
  return std::nullopt;
}

std::vector<std::int32_t> boxed_answer(const io::BraceTokens& braces,
                                       std::span<const std::int32_t> ids) {
  const std::optional<std::size_t> end = box_end(braces, ids);
  if (!end) return {};
  std::vector<std::int32_t> answer(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(*end));
  const std::optional<std::int32_t> keep = braces.at(answer.back()).keep;
  answer.pop_back();
  if (keep) answer.push_back(*keep);
  return answer;
}

}  // namespace nanoinfer::signals
