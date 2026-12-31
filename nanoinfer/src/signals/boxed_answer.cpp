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
  const bool keep = braces.at(ids[*end - 1]).keep;
  return {ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(*end - (keep ? 0 : 1))};
}

}  // namespace nanoinfer::signals
