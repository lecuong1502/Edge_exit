#pragma once

// Helpers shared by the kernel implementations. See nanoinfer/kernels/kernel.h for the rules
// every kernel follows.

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/kernels/kv_layout.h"

namespace nanoinfer::kernels {

inline constexpr int kLanes = 32;  // Threads per warp.

constexpr int div_ceil(int a, int b) { return (a + b - 1) / b; }

inline void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(what);
}

inline void check_launch(const char* kernel) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("launching ") + kernel +
                             " failed: " + cudaGetErrorString(err));
  }
}

// The cache entry of token t of a sequence (nanoinfer/kernels/kv_layout.h), or -1 if t is not one
// of its tokens.
__device__ __forceinline__ int kv_entry(const KvSequence& s, int t) {
  if (t < 0 || t >= s.shared + s.own_capacity) return -1;
  return t < s.shared ? s.shared_first + t : s.own_first + (t - s.shared);
}

// The two BF16 values packed in a 32-bit word, low half first, as FP32.
__device__ __forceinline__ void unpack_bf16(std::uint32_t word, float* out) {
  out[0] = to_float(Bf16{static_cast<std::uint16_t>(word & 0xFFFFu)});
  out[1] = to_float(Bf16{static_cast<std::uint16_t>(word >> 16)});
}

// Sums one value per lane with a fixed butterfly: lanes 16 apart, then 8, 4, 2, 1. All 32 lanes
// must be active. Addition commutes, so every lane gets the same bits.
template <typename T>
__device__ __forceinline__ T warp_sum(T v) {
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

// The largest value over the lanes. NaNs are ignored.
__device__ __forceinline__ float warp_max(float v) {
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
  }
  return v;
}

__device__ __forceinline__ int warp_max(int v) {
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
  }
  return v;
}

// The greedy token of a row: its largest logit and that logit's lowest ID.
struct Best {
  float logit;
  int id;  // INT_MAX for "no logit seen", -1 for "saw a NaN".
};

// The larger logit, or on a tie the lower ID; a NaN (id -1) beats everything, so it is never lost.
__device__ __forceinline__ Best best_or_nan(Best a, Best b) {
  if (a.id < 0 || b.id < 0) return {0.0f, -1};
  if (a.logit != b.logit) return a.logit > b.logit ? a : b;
  return a.id < b.id ? a : b;
}

// best_or_nan() over the lanes; every lane gets the result.
__device__ __forceinline__ Best warp_best(Best b) {
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    b = best_or_nan(b, {__shfl_xor_sync(0xFFFFFFFFu, b.logit, offset),
                        __shfl_xor_sync(0xFFFFFFFFu, b.id, offset)});
  }
  return b;
}

}  // namespace nanoinfer::kernels
