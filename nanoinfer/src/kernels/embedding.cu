#include "nanoinfer/kernels/embedding.h"

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kThreads = 256;

__global__ void embedding_kernel(const Bf16* __restrict__ weight, int vocab, int hidden,
                                 const std::int32_t* __restrict__ ids, Bf16* __restrict__ y) {
  const int row = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= hidden) return;
  const std::int32_t id = ids[row];
  const bool valid = id >= 0 && id < vocab;
  y[static_cast<std::size_t>(row) * hidden + i] =
      valid ? weight[static_cast<std::size_t>(id) * hidden + i] : Bf16{kBf16NanBits};
}

}  // namespace

void embedding(const Bf16* weight, int vocab, int hidden, const std::int32_t* ids, int rows,
               Bf16* y, cudaStream_t stream) {
  require(vocab > 0 && hidden > 0 && rows > 0, "embedding: vocab, hidden, and rows must be > 0");
  embedding_kernel<<<dim3(div_ceil(hidden, kThreads), rows), kThreads, 0, stream>>>(weight, vocab,
                                                                                    hidden, ids, y);
  check_launch("embedding");
}

}  // namespace nanoinfer::kernels
