#pragma once

// Quantizes the input of FP8 linear layers: y[r] is what a layer reads in place of x[r], by the
// rule of nanoinfer/kernels/fp8.h. It is a step of its own, because several layers may read the
// same input.
//
// Determinism: a row's scale is an integer maximum over that row alone, which has no order, and
// everything else is elementwise.

#include "nanoinfer/kernels/fp8.h"
#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// x, y: [rows, in]; 1 <= rows <= kMaxRows. y may be x.
void fp8_input(const Bf16* x, int in, int rows, Bf16* y, cudaStream_t stream);

}  // namespace nanoinfer::kernels
