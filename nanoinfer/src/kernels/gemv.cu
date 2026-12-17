#include "nanoinfer/kernels/gemv.h"

#include <cstdint>
#include <utility>

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kGroup = 8;  // BF16 values per 16-byte load. Part of the reduction order.

// How outputs are spread over blocks. This does not affect any result.
constexpr int kWarps = 8;
constexpr int kOutputsPerBlock = 32;

struct Group {
  float v[kGroup];
};

__device__ __forceinline__ Group load_group(const Bf16* p) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const std::uint32_t words[4] = {u.x, u.y, u.z, u.w};
  Group g;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    g.v[2 * i] = to_float(Bf16{static_cast<std::uint16_t>(words[i] & 0xFFFFu)});
    g.v[2 * i + 1] = to_float(Bf16{static_cast<std::uint16_t>(words[i] >> 16)});
  }
  return g;
}

__device__ __forceinline__ void store(Bf16* y, float v) { *y = to_bf16(v); }
__device__ __forceinline__ void store(float* y, float v) { *y = v; }

template <int Rows, typename Out>
__global__ void gemv_kernel(const Bf16* __restrict__ weight, const Bf16* __restrict__ bias,
                            const Bf16* __restrict__ x, int in, int out, Out* __restrict__ y) {
  const int warp = threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  const int groups = in / kGroup;
  for (int i = warp; i < kOutputsPerBlock; i += kWarps) {
    const int o = blockIdx.x * kOutputsPerBlock + i;
    if (o >= out) return;
    const Bf16* w = weight + static_cast<std::size_t>(o) * in;

    float acc[Rows] = {};
    for (int g = lane; g < groups; g += kLanes) {
      const Group wg = load_group(w + g * kGroup);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const Group xg = load_group(x + r * in + g * kGroup);
#pragma unroll
        for (int j = 0; j < kGroup; ++j) acc[r] = fmaf(wg.v[j], xg.v[j], acc[r]);
      }
    }
    const float b = bias != nullptr ? to_float(bias[o]) : 0.0f;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const float sum = warp_sum(acc[r]);
      if (lane == r) store(&y[static_cast<std::size_t>(r) * out + o], sum + b);
    }
  }
}
static_assert(kMaxRows <= kLanes, "each row's result is written by its own lane");

template <typename Out>
void launch(const Linear& a, const Bf16* x, int rows, Out* y, cudaStream_t stream) {
  require(a.in > 0 && a.in % kGroup == 0, "gemv: `in` must be a positive multiple of 8");
  require(a.out > 0, "gemv: `out` must be > 0");
  require(rows >= 1 && rows <= kMaxRows, "gemv: rows must be in [1, kMaxRows]");
  require(reinterpret_cast<std::uintptr_t>(a.weight) % 16 == 0 &&
              reinterpret_cast<std::uintptr_t>(x) % 16 == 0,
          "gemv: weight and x must be 16-byte aligned");
  // One instantiation per row count, so the accumulators live in registers.
  [&]<int... I>(std::integer_sequence<int, I...>) {
    ((rows == I + 1 ? gemv_kernel<I + 1, Out>
          <<<div_ceil(a.out, kOutputsPerBlock), kWarps * kLanes, 0, stream>>>(a.weight, a.bias, x,
                                                                              a.in, a.out, y)
                    : void()),
     ...);
  }(std::make_integer_sequence<int, kMaxRows>{});
  check_launch("gemv");
}

}  // namespace

void gemv(const Linear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream) {
  launch(a, x, rows, y, stream);
}

void gemv(const Linear& a, const Bf16* x, int rows, float* y, cudaStream_t stream) {
  launch(a, x, rows, y, stream);
}

}  // namespace nanoinfer::kernels
