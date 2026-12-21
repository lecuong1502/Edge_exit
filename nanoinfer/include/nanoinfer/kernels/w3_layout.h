#pragma once

// How a W3 linear layer is laid out for gemv() (docs/SPEC.md §4.6): as compressed-tensors stores
// it, so nothing is repacked. CUDA-free.
//
// The 3-bit integers of an output are one little-endian bit stream: input i is bits [3 * i,
// 3 * i + 3) of its row of 32-bit words, stored as q + 4. A group of 128 inputs is 12 whole words,
// so a row has in / 128 * 12 of them. Each group has a BF16 scale: [out, in / 128], row-major.
//
// The weight is q * scale, which FP32 holds exactly.

namespace nanoinfer::kernels {

inline constexpr int kW3GroupSize = 128;     // Inputs that share a scale.
inline constexpr int kW3WordsPerGroup = 12;  // 128 * 3 / 32

}  // namespace nanoinfer::kernels
