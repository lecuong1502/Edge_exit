#pragma once

// What the integer weight formats, W4 and W3, have in common (docs/SPEC.md §4.6). CUDA-free.

namespace nanoinfer::kernels {

inline constexpr int kIntGroupSize = 128;  // Inputs that share a scale and, in W4, a zero point.

}  // namespace nanoinfer::kernels
