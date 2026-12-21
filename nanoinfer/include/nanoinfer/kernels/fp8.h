#pragma once

// FP8 E4M3 values, and the rule by which an FP8 model quantizes each linear layer's input
// (docs/SPEC.md §6.8). The same on the host and on the device. CUDA-free.
//
// The rule is compressed-tensors' dynamic per-token quantization, with every step in BF16. For a
// row x:
//   s = BF16(max|x| / 448), or 2^-7 if that is 0;
//   y = BF16(x[i] / s), clamped to [-448, 448] and rounded to E4M3, ties to even;
//   the layer reads BF16(y * s).
// A row with a NaN or an infinity becomes NaN throughout.

#include <cmath>
#include <cstdint>
#include <cstring>

#include "nanoinfer/kernels/bf16.h"

namespace nanoinfer::kernels {

inline constexpr float kFp8Max = 448.0f;  // The largest finite E4M3 value.

// An FP8 layer's input size must be a multiple of this: gemv() reads its weights in such chunks.
inline constexpr int kFp8InputMultiple = 16;

// A raw E4M3 value: sign, 4 exponent bits (bias 7), 3 mantissa bits. S.1111.111 is NaN, and there
// are no infinities.
struct Fp8 {
  std::uint8_t bits;
};

NANOINFER_HOST_DEVICE inline bool is_nan(Fp8 v) { return (v.bits & 0x7Fu) == 0x7Fu; }

// Exact, subnormals included. `v` must not be NaN: this is the path every weight takes, so weights
// are checked once, when they are loaded.
NANOINFER_HOST_DEVICE inline float to_float(Fp8 v) {
  // With the same fields in FP32's places, the exponent bias is 120 too large.
  const std::uint32_t b = v.bits;
  const std::uint32_t u = ((b & 0x80u) << 24) | ((b & 0x7Fu) << 20);
  float f;
  memcpy(&f, &u, sizeof f);
  return f * 0x1p120f;
}

// The nearest E4M3 value, ties to even, as FP32. |f| must be at most kFp8Max, or f NaN.
NANOINFER_HOST_DEVICE inline float round_to_fp8(float f) {
  if (fabsf(f) < 0x1p-6f) return rintf(f * 0x1p9f) * 0x1p-9f;  // Subnormal: multiples of 2^-9.
  std::uint32_t u;
  memcpy(&u, &f, sizeof u);
  u = (u + 0x7FFFFu + ((u >> 20) & 1u)) & 0xFFF00000u;  // As in to_bf16(), to 3 mantissa bits.
  memcpy(&f, &u, sizeof f);
  return f;
}

// The scale s of a row whose largest |x| is `max_abs`.
NANOINFER_HOST_DEVICE inline Bf16 fp8_input_scale(Bf16 max_abs) {
  const Bf16 s = to_bf16(to_float(max_abs) / kFp8Max);
  return s.bits == 0 ? to_bf16(0x1p-7f) : s;
}

// What the layer reads in place of x, in a row of scale s.
NANOINFER_HOST_DEVICE inline Bf16 fp8_input_value(Bf16 x, Bf16 s) {
  float y = to_float(to_bf16(to_float(x) / to_float(s)));
  if (y > kFp8Max) y = kFp8Max;  // Comparisons, so that a NaN stays one.
  if (y < -kFp8Max) y = -kFp8Max;
  return to_bf16(round_to_fp8(y) * to_float(s));
}

}  // namespace nanoinfer::kernels
