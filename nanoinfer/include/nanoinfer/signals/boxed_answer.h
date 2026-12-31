#pragma once

// The answer that a probe writes after a prompt ending in "\boxed{", in token IDs (docs/SPEC.md
// §6.4, ADR-0006). CUDA-free.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "nanoinfer/io/run_spec.h"

namespace nanoinfer::signals {

// How many of `ids` there are up to the token that closes the box, that token included; nullopt if
// the box is still open. The box closes at the first "}" without a "{" of its own after the
// prompt's.
std::optional<std::size_t> box_end(const io::BraceTokens& braces,
                                   std::span<const std::int32_t> ids);

// The tokens in the box; empty if it is empty or never closes. The closing token is left out, so
// that "}" and "}." end the same answer, unless it holds text of the answer, such as
// ")}"; then io::BraceToken::keep takes its place.
//
// Two answers with the same text can still differ, since tokens can split it in other places:
// "}}" that ends \frac{1}{2} and its box leaves out both braces, and "}", "}" only the second.
std::vector<std::int32_t> boxed_answer(const io::BraceTokens& braces,
                                       std::span<const std::int32_t> ids);

}  // namespace nanoinfer::signals
