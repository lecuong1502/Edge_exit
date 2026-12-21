#include "nanoinfer/kernels/gemv_w4.h"

#include <cstdint>
#include <utility>

#include "common.cuh"
#include "gemv_args.h"

namespace nanoinfer::kernels {

namespace {

constexpr int kChunk = 16;  // Inputs a lane takes at once. Part of the reduction order.
constexpr int kChunksPerGroup = kW4GroupSize / kChunk;
static_assert(kChunk == 2 * kW4InputsPerWord, "a chunk is the uint2 it is loaded as");

// How outputs are spread over blocks. This does not affect any result.
constexpr int kWarps = 8;
constexpr int kOutputsPerBlock = 32;

// q - zero of the 16 integers of a chunk, stored as q + 8. ORed into the mantissa of 2^23, a small
// integer n makes the float 2^23 + n, so one exact subtraction converts it and takes off the zero
// point. That avoids 16 integer-to-float conversions, which run at a lower rate.
__device__ __forceinline__ void unpack_w4(uint2 words, int zero, float* out) {
  const float base = 8388608.0f + static_cast<float>(8 + zero);
#pragma unroll
  for (int j = 0; j < kW4InputsPerWord; ++j) {
    out[j] = __uint_as_float(0x4B000000u | ((words.x >> (4 * j)) & 0xFu)) - base;
    out[kW4InputsPerWord + j] = __uint_as_float(0x4B000000u | ((words.y >> (4 * j)) & 0xFu)) - base;
  }
}

__device__ __forceinline__ void load_chunk(const Bf16* p, float* out) {
  const uint4* u = reinterpret_cast<const uint4*>(p);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 v = u[i];
    unpack_bf16(v.x, out + 8 * i);
    unpack_bf16(v.y, out + 8 * i + 2);
    unpack_bf16(v.z, out + 8 * i + 4);
    unpack_bf16(v.w, out + 8 * i + 6);
  }
}

template <int Rows>
__global__ void gemv_w4_kernel(const std::uint32_t* __restrict__ weight,
                               const W4Group* __restrict__ groups, const Bf16* __restrict__ bias,
                               const Bf16* __restrict__ x, int in, int out, Bf16* __restrict__ y) {
  const int warp = threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  const int chunks = in / kChunk;
  for (int i = warp; i < kOutputsPerBlock; i += kWarps) {
    const int o = blockIdx.x * kOutputsPerBlock + i;
    if (o >= out) return;
    const uint2* w = reinterpret_cast<const uint2*>(weight) + static_cast<std::size_t>(o) * chunks;
    const W4Group* g = groups + static_cast<std::size_t>(o) * (in / kW4GroupSize);

    float acc[Rows] = {};
    for (int c = lane; c < chunks; c += kLanes) {
      const W4Group group = g[c / kChunksPerGroup];
      const float scale = to_float(group.scale);
      float q[kChunk];
      unpack_w4(w[c], group.zero, q);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        float v[kChunk];
        load_chunk(x + r * in + c * kChunk, v);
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
static_assert(kMaxRows <= kLanes, "each row's result is written by its own lane");

}  // namespace

void check_gemv_args(const W4Linear& a, const Bf16* x, int rows) {
  require(a.in > 0 && a.in % kW4GroupSize == 0,
          "gemv: `in` of a W4 layer must be a positive multiple of 128");
  require(a.out > 0, "gemv: `out` must be > 0");
  require(rows >= 1 && rows <= kMaxRows, "gemv: rows must be in [1, kMaxRows]");
  require(reinterpret_cast<std::uintptr_t>(a.weight) % 8 == 0 &&
              reinterpret_cast<std::uintptr_t>(x) % 16 == 0,
          "gemv: W4 weights must be 8-byte aligned, and x 16-byte aligned");
}

void gemv(const W4Linear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream) {
  check_gemv_args(a, x, rows);
  // One instantiation per row count, so the accumulators live in registers.
  [&]<int... I>(std::integer_sequence<int, I...>) {
    ((rows == I + 1 ? gemv_w4_kernel<I + 1>
          <<<div_ceil(a.out, kOutputsPerBlock), kWarps * kLanes, 0, stream>>>(
              a.weight, a.groups, a.bias, x, a.in, a.out, y)
                    : void()),
     ...);
  }(std::make_integer_sequence<int, kMaxRows>{});
  check_launch("W4 gemv");
}

}  // namespace nanoinfer::kernels
