#pragma once

// Rotary position embedding, in the layout transformers uses for Qwen2 ("neox"): the pair
// (x[i], x[i + head_dim/2]) turns by the angle position * theta^(-2i / head_dim).
//
// Determinism: no reductions. The frequencies and the sines and cosines are computed on the GPU,
// never by the host's libm, whose results can differ between machines.

#include <cstdint>

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// Writes the head_dim/2 frequencies theta^(-2i / head_dim), computed in FP64 and rounded to FP32.
// Call once per model, at load time.
void rope_inv_freq(double theta, int head_dim, float* inv_freq, cudaStream_t stream);

// x, y: [rows, heads, head_dim]; positions: [rows]. The angle is the FP32 product of position and
// frequency, as in transformers. y may be x. Use one call for queries and one for keys.
void rope(const Bf16* x, const std::int32_t* positions, const float* inv_freq, int rows, int heads,
          int head_dim, Bf16* y, cudaStream_t stream);

}  // namespace nanoinfer::kernels
