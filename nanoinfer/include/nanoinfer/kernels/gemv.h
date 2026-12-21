#pragma once

// BF16 matrix-vector product for a small number of rows: y[r] = weight @ x[r] + bias.
//
// Used for the linear layers of a BF16 model and, with FP32 output, for every model's LM head
// (quantized layers: gemv_w4.h, gemv_w3.h, gemv_fp8.h). One warp computes one output for all rows
// at once, so the weights are read once whatever the number of rows.
//
// Determinism: the sum for one output depends only on `in`. Inputs are taken in groups of 8, and
// lane t of the warp adds groups t, t + 32, t + 64, ... element by element in order with fmaf().
// The 32 lane sums are then added with a fixed butterfly, and the bias is added last. Each row
// has its own accumulator, and the row count only says how many accumulators there are.

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// A linear layer in the weight-file layout (SPEC §4.6).
struct Linear {
  const Bf16* weight = nullptr;  // [out, in], row-major; 16-byte aligned.
  const Bf16* bias = nullptr;    // [out], or null for none.
  int in = 0;                    // A multiple of 8.
  int out = 0;
};

// x: [rows, in], 16-byte aligned; y: [rows, out]; 1 <= rows <= kMaxRows.
void gemv(const Linear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream);

// The same sums without the final rounding to BF16. This is the LM head: y holds the logits.
void gemv(const Linear& a, const Bf16* x, int rows, float* y, cudaStream_t stream);

}  // namespace nanoinfer::kernels
