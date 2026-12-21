#pragma once

// The GEMV kernel of every quantized weight format (W4, W3, FP8). The format only says how to read
// a chunk of weights; the reduction order is here, and each format's header states it.

#include <cstdint>
#include <utility>

#include "common.cuh"
#include "nanoinfer/kernels/int_layout.h"

namespace nanoinfer::kernels {

inline constexpr int kChunk = 16;  // Inputs a lane takes at once. Part of the reduction order.

// How outputs are spread over blocks. This does not affect any result.
inline constexpr int kWarps = 8;
inline constexpr int kOutputsPerBlock = 32;

// The eight integers in the low bits of `word`, `Bits` each, less `offset`: ORed into the mantissa
// of 2^23, a small integer n makes the float 2^23 + n, so one exact subtraction converts it and
// takes off the offset. That avoids integer-to-float conversions, which run at a lower rate.
template <int Bits>
__device__ __forceinline__ void unpack_8_ints(std::uint32_t word, int offset, float* out) {
  const float base = 8388608.0f + static_cast<float>(offset);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    out[j] = __uint_as_float(0x4B000000u | ((word >> (Bits * j)) & ((1u << Bits) - 1u))) - base;
  }
}

__device__ __forceinline__ void load_input_chunk(const Bf16* p, float* out) {
  const uint4* u = reinterpret_cast<const uint4*>(p);
#pragma unroll
  for (int i = 0; i < kChunk / 8; ++i) {
    const uint4 v = u[i];
    unpack_bf16(v.x, out + 8 * i);
    unpack_bf16(v.y, out + 8 * i + 2);
    unpack_bf16(v.z, out + 8 * i + 4);
    unpack_bf16(v.w, out + 8 * i + 6);
  }
}

// `Weights` has row(o, in), whose chunk(c, q) sets q to the chunk's 16 unscaled weights (integers
// less their zero point, or FP8 values) and returns their scale.
template <int Rows, typename Weights>
__global__ void gemv_quantized_kernel(Weights weights, const Bf16* __restrict__ bias,
                                      const Bf16* __restrict__ x, int in, int out,
                                      Bf16* __restrict__ y) {
  static_assert(kMaxRows <= kLanes, "each row's result is written by its own lane");
  const int warp = threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  const int chunks = in / kChunk;
  for (int i = warp; i < kOutputsPerBlock; i += kWarps) {
    const int o = blockIdx.x * kOutputsPerBlock + i;
    if (o >= out) return;
    const auto row = weights.row(o, in);

    float acc[Rows] = {};
    for (int c = lane; c < chunks; c += kLanes) {
      float q[kChunk];
      const float scale = row.chunk(c, q);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        float v[kChunk];
        load_input_chunk(x + r * in + c * kChunk, v);
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < kChunk; ++j) s = fmaf(q[j], v[j], s);
        acc[r] = fmaf(scale, s, acc[r]);
      }
    }
    const float b = bias != nullptr ? to_float(bias[o]) : 0.0f;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const float sum = warp_sum(acc[r]);
      if (lane == r) y[static_cast<std::size_t>(r) * out + o] = to_bf16(sum + b);
    }
  }
}

// What check_gemv_args() checks in every quantized format.
inline void check_quantized_gemv_args(int out, const Bf16* x, int rows) {
  require(out > 0, "gemv: `out` must be > 0");
  require(rows >= 1 && rows <= kMaxRows, "gemv: rows must be in [1, kMaxRows]");
  require(reinterpret_cast<std::uintptr_t>(x) % 16 == 0, "gemv: x must be 16-byte aligned");
}

// And in every integer format.
inline void check_gemv_int_args(int in, int out, const Bf16* x, int rows) {
  require(in > 0 && in % kIntGroupSize == 0,
          "gemv: `in` of a W4 or W3 layer must be a positive multiple of 128");
  check_quantized_gemv_args(out, x, rows);
}

// One instantiation per row count, so the accumulators live in registers.
template <typename Weights>
void launch_gemv_quantized(const Weights& weights, const Bf16* bias, const Bf16* x, int in, int out,
                           int rows, Bf16* y, cudaStream_t stream) {
  [&]<int... I>(std::integer_sequence<int, I...>) {
    ((rows == I + 1 ? gemv_quantized_kernel<I + 1, Weights>
          <<<div_ceil(out, kOutputsPerBlock), kWarps * kLanes, 0, stream>>>(weights, bias, x, in,
                                                                            out, y)
                    : void()),
     ...);
  }(std::make_integer_sequence<int, kMaxRows>{});
}

}  // namespace nanoinfer::kernels
