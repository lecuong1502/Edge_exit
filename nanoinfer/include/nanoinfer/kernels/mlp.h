#pragma once

// SiLU-gated MLP: y = down @ (silu(gate @ x) * (up @ x)).
//
// Determinism: three gemv() calls (see gemv.h, gemv_w4.h, and gemv_w3.h) and one elementwise step
// with no reductions. The gate and up outputs, and their gated product, are rounded to BF16.

#include <cstddef>

#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/kernels/linear.h"

namespace nanoinfer::kernels {

struct MlpWeights {
  AnyLinear gate;  // hidden -> intermediate
  AnyLinear up;    // hidden -> intermediate
  AnyLinear down;  // intermediate -> hidden
};

// BF16 values of scratch that mlp() needs.
std::size_t mlp_scratch_size(const MlpWeights& w, int rows);

// x, y: [rows, hidden]; 1 <= rows <= kMaxRows. x and scratch must be 16-byte aligned, and the
// sizes what the layers' formats need (gemv.h, gemv_w4.h, gemv_w3.h).
void mlp(const MlpWeights& w, const Bf16* x, int rows, Bf16* scratch, Bf16* y, cudaStream_t stream);

}  // namespace nanoinfer::kernels
