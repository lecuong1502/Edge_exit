#include "nanoinfer/kernels/logit_hash.h"

#include <bit>

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * kLanes;

// One block per row. Integer sums are exact, so the split does not matter.
__global__ void logit_hash_kernel(const float* __restrict__ logits, int vocab,
                                  std::uint64_t* __restrict__ hashes) {
  __shared__ std::uint64_t warp_sums[kWarps];
  const int tid = threadIdx.x;
  const float* row = logits + static_cast<std::size_t>(blockIdx.x) * vocab;
  std::uint64_t sum = 0;
  for (int i = tid; i < vocab; i += kThreads) {
    sum += logit_hash_term(static_cast<std::uint32_t>(i), __float_as_uint(row[i]));
  }
  sum = warp_sum(sum);
  if (tid % kLanes == 0) warp_sums[tid / kLanes] = sum;
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < kWarps; ++w) sum += warp_sums[w];
    hashes[blockIdx.x] = logit_hash_finish(sum, vocab);
  }
}

}  // namespace

std::uint64_t logit_hash(std::span<const float> row) {
  std::uint64_t sum = 0;
  for (std::size_t i = 0; i < row.size(); ++i) {
    sum += logit_hash_term(static_cast<std::uint32_t>(i), std::bit_cast<std::uint32_t>(row[i]));
  }
  return logit_hash_finish(sum, static_cast<int>(row.size()));
}

void logit_hash(const float* logits, int vocab, int rows, std::uint64_t* hashes,
                cudaStream_t stream) {
  require(vocab > 0 && rows > 0, "logit_hash: vocab and rows must be > 0");
  logit_hash_kernel<<<rows, kThreads, 0, stream>>>(logits, vocab, hashes);
  check_launch("logit_hash");
}

}  // namespace nanoinfer::kernels
