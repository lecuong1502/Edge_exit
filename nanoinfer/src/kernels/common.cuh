#pragma once

// Helpers shared by the kernel implementations. See nanoinfer/kernels/kernel.h for the rules
// every kernel follows.

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "nanoinfer/kernels/kernel.h"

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

}  // namespace nanoinfer::kernels
