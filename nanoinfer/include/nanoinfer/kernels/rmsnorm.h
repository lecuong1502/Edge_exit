#pragma once

// RMSNorm: y = weight * x / sqrt(mean(x²) + eps).
//
// Determinism: the sum of squares runs over 128 threads, each adding elements t, t + 128,
// t + 256, ... in order with fmaf(). Each group of 32 threads is summed with a fixed butterfly,
// and the four group sums are added in order. The order depends only on `hidden`.

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// x, y: [rows, hidden]; weight: [hidden]. y may be x.
void rmsnorm(const Bf16* x, const Bf16* weight, int hidden, int rows, float eps, Bf16* y,
             cudaStream_t stream);

}  // namespace nanoinfer::kernels
