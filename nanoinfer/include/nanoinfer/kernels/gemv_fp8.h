#pragma once

// FP8 matrix-vector product for a small number of rows: y[r] = scale * (weight @ x[r]) + bias, with
// FP8 E4M3 weights and a BF16 scale per output.
//
// `x` must be the quantized input that fp8_input() gives (nanoinfer/kernels/fp8_input.h); gemv()
// reads it as it is. The weights keep the layout of the file: [out, in], row-major.
//
// Determinism: the sum for one output depends only on `in`, in the same order as gemv_w4.h's.
// Inputs are taken in chunks of 16. For each chunk, s = sum of w * x, added element by element in
// order with fmaf(), starting from 0. Lane t of the warp takes chunks t, t + 32, t + 64, ... and
// adds scale * s of each with fmaf(). The 32 lane sums are then added with a fixed butterfly, and
// the bias is added last. w is exact, so no weight is ever rounded.

#include "nanoinfer/kernels/fp8.h"
#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

struct Fp8Linear {
  const Fp8* weight = nullptr;   // [out, in]; 16-byte aligned; no NaN.
  const Bf16* scales = nullptr;  // [out]
  const Bf16* bias = nullptr;    // [out], or null for none.
  int in = 0;                    // A multiple of 16.
  int out = 0;
};

// x: [rows, in], 16-byte aligned; y: [rows, out]; 1 <= rows <= kMaxRows.
void gemv(const Fp8Linear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream);

}  // namespace nanoinfer::kernels
