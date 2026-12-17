#pragma once

// The most likely token of each row of logits: greedy decoding.
//
// Determinism: comparisons are exact, and a tie goes to the lowest ID, so the result does not
// depend on the order of the search.

#include <cstdint>

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// logits: [rows, vocab]; ids: [rows]. A row with a NaN logit gives -1, never a token.
void argmax(const float* logits, int vocab, int rows, std::int32_t* ids, cudaStream_t stream);

}  // namespace nanoinfer::kernels
