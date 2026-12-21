#pragma once

// W4 matrix-vector product for a small number of rows: y[r] = weight @ x[r] + bias, with 4-bit
// weights in groups of 128 (nanoinfer/kernels/w4_layout.h).
//
// Our own kernel, not Marlin: docs/adr/0011-own-w4-gemv.md. It is built like gemv(): one warp
// computes one output for all rows at once.
//
// Determinism: the sum for one output depends only on `in`. Inputs are taken in chunks of 16, all
// of one group. For each chunk, s = sum of (q - zero) * x, added element by element in order with
// fmaf(), starting from 0. Lane t of the warp takes chunks t, t + 32, t + 64, ... and adds
// scale * s of each with fmaf(). The 32 lane sums are then added with a fixed butterfly, and the
// bias is added last. (q - zero) is exact, so no weight is ever rounded.

#include <cstdint>

#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/kernels/w4_layout.h"

namespace nanoinfer::kernels {

struct W4Linear {
  const std::uint32_t* weight = nullptr;  // [out, in / 8]; 8-byte aligned.
  const W4Group* groups = nullptr;        // [out, in / 128]
  const Bf16* bias = nullptr;             // [out], or null for none.
  int in = 0;                             // A multiple of 128.
  int out = 0;
};

// x: [rows, in], 16-byte aligned; y: [rows, out]; 1 <= rows <= kMaxRows.
void gemv(const W4Linear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream);

}  // namespace nanoinfer::kernels
