#pragma once

// Token embedding lookup: y[r] = weight[ids[r]].
//
// Determinism: an exact copy, with no arithmetic.

#include <cstdint>

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// weight: [vocab, hidden]; ids: [rows]; y: [rows, hidden].
// A row whose ID is outside [0, vocab) is filled with NaN, so a bad ID cannot go unnoticed.
void embedding(const Bf16* weight, int vocab, int hidden, const std::int32_t* ids, int rows,
               Bf16* y, cudaStream_t stream);

}  // namespace nanoinfer::kernels
