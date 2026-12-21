#pragma once

// How a W4 linear layer is laid out for gemv() (docs/SPEC.md §4.6). CUDA-free.
//
// The integers stay as compressed-tensors packs them: [out, in / 8] 32-bit words, row-major.
// Input i of an output is bits [4 * (i % 8), 4 * (i % 8) + 4) of word i / 8 of its row, stored as
// q + 8. The scales and zero points, which the file keeps apart and packs differently, are joined
// into one W4Group per group of 128 inputs: [out, in / 128], row-major.
//
// The weight is (q - zero) * scale, which FP32 holds exactly.

#include <cstdint>

#include "nanoinfer/kernels/bf16.h"

namespace nanoinfer::kernels {

inline constexpr int kW4GroupSize = 128;    // Inputs that share a scale and a zero point.
inline constexpr int kW4InputsPerWord = 8;  // 4-bit integers in a 32-bit word.

struct W4Group {
  Bf16 scale;
  std::int16_t zero;  // In [-8, 7]; 0 for a symmetric model.
};
static_assert(sizeof(W4Group) == 4);

}  // namespace nanoinfer::kernels
