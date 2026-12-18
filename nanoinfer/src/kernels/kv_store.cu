#include "nanoinfer/kernels/kv_store.h"

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kThreads = 256;

__global__ void kv_store_kernel(const Bf16* __restrict__ x, int width,
                                const KvSequence* __restrict__ sequences,
                                const std::int32_t* __restrict__ positions,
                                Bf16* __restrict__ cache) {
  const int row = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const KvSequence s = sequences[row];
  const int position = positions[row];
  const int cache_row = kv_row(s, position);
  if (i >= width || position < s.shared || cache_row < 0) return;
  cache[static_cast<std::size_t>(cache_row) * width + i] =
      x[static_cast<std::size_t>(row) * width + i];
}

}  // namespace

void kv_store(const Bf16* x, int width, const KvSequence* sequences, const std::int32_t* positions,
              int rows, Bf16* cache, cudaStream_t stream) {
  require(width > 0 && rows > 0, "kv_store: width and rows must be > 0");
  kv_store_kernel<<<dim3(div_ceil(width, kThreads), rows), kThreads, 0, stream>>>(
      x, width, sequences, positions, cache);
  check_launch("kv_store");
}

}  // namespace nanoinfer::kernels
