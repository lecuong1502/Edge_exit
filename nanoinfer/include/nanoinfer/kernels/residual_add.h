#pragma once

// Residual connection: y = residual + x, rounded once to BF16.
//
// Determinism: elementwise, with no reductions.

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// residual, x, y: [rows, hidden]. y may be residual or x.
void residual_add(const Bf16* residual, const Bf16* x, int hidden, int rows, Bf16* y,
                  cudaStream_t stream);

}  // namespace nanoinfer::kernels
