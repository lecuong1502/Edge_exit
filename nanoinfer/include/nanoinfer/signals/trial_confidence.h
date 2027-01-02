#pragma once

// How sure the model is of DEER's trial answer (docs/SPEC.md §6.4). The paper and the code it
// follows are cited at trial_answer_confidence() (signals/extractor.h). CUDA-free.

#include <span>

namespace nanoinfer::signals {

enum class Mean { kArithmetic, kGeometric };

// The mean probability of a trial answer's tokens, from their log probabilities, without the first
// token: the "{" after "\boxed". 0, which is no confidence, if there is no other token.
float trial_confidence(std::span<const float> logprobs, Mean mean);

}  // namespace nanoinfer::signals
