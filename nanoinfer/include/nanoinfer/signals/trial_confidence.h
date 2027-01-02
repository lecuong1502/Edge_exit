#pragma once

// DEER's trial answer: where it ends, and how sure the model is of it (docs/SPEC.md §6.4). The
// paper and the code it follows are cited at trial_answer_confidence() (signals/extractor.h).
// CUDA-free.

#include <cstdint>
#include <span>

#include "nanoinfer/io/run_spec.h"

namespace nanoinfer::signals {

// Whether one of the table's stop strings occurs in the text of `ids`.
bool stops(const io::StopTable& table, std::span<const std::int32_t> ids);

enum class Mean { kArithmetic, kGeometric };

// The mean probability of a trial answer's tokens, from their log probabilities, without the first
// token: the "{" after "\boxed". 0, which is no confidence, if there is no other token.
float trial_confidence(std::span<const float> logprobs, Mean mean);

}  // namespace nanoinfer::signals
