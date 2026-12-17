#pragma once

// SiLU-gated MLP: y = down @ (silu(gate @ x) * (up @ x)).
//
// Determinism: three gemv() calls (see gemv.h) and one elementwise step with no reductions. The
// gate and up outputs, and their gated product, are rounded to BF16.

#include <cstddef>

#include "nanoinfer/kernels/gemv.h"
#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

struct MlpWeights {
  Linear gate;  // hidden -> intermediate
  Linear up;    // hidden -> intermediate
  Linear down;  // intermediate -> hidden
};

// BF16 values of scratch that mlp() needs.
std::size_t mlp_scratch_size(const MlpWeights& w, int rows);

// x, y: [rows, hidden]; 1 <= rows <= kMaxRows. x and scratch must be 16-byte aligned, and the
// intermediate size a multiple of 8 (see gemv.h).
void mlp(const MlpWeights& w, const Bf16* x, int rows, Bf16* scratch, Bf16* y, cudaStream_t stream);

}  // namespace nanoinfer::kernels
