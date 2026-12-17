#include "nanoinfer/kernels/kv_store.h"

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kThreads = 256;

__global__ void kv_store_kernel(const Bf16* __restrict__ x, int width,
                                const std::int32_t* __restrict__ slots,
                                const std::int32_t* __restrict__ positions, int capacity,
                                Bf16* __restrict__ cache) {
  const int row = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int position = positions[row];
  if (i >= width || position < 0 || position >= capacity) return;
  cache[(static_cast<std::size_t>(slots[row]) * capacity + position) * width + i] =
      x[static_cast<std::size_t>(row) * width + i];
}

}  // namespace

void kv_store(const Bf16* x, int width, const std::int32_t* slots, const std::int32_t* positions,
              int rows, int capacity, Bf16* cache, cudaStream_t stream) {
  require(width > 0 && rows > 0 && capacity > 0, "kv_store: width, rows, and capacity must be > 0");
  kv_store_kernel<<<dim3(div_ceil(width, kThreads), rows), kThreads, 0, stream>>>(
      x, width, slots, positions, capacity, cache);
  check_launch("kv_store");
}

}  // namespace nanoinfer::kernels
