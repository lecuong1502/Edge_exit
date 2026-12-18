#include "nanoinfer/kernels/argmax.h"

#include <climits>

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kWarps = 32;
constexpr int kThreads = kWarps * kLanes;

// One block per row.
__global__ void argmax_kernel(const float* __restrict__ logits, int vocab,
                              std::int32_t* __restrict__ ids) {
  __shared__ Best warp_bests[kWarps];
  const int tid = threadIdx.x, lane = tid % kLanes;
  const float* row = logits + static_cast<std::size_t>(blockIdx.x) * vocab;

  Best best{-INFINITY, INT_MAX};
  for (int i = tid; i < vocab; i += kThreads) {
    const float z = row[i];
    best = best_or_nan(best, {z, isnan(z) ? -1 : i});
  }
  best = warp_best(best);
  if (lane == 0) warp_bests[tid / kLanes] = best;
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < kWarps; ++w) best = best_or_nan(best, warp_bests[w]);
    ids[blockIdx.x] = best.id;
  }
}

}  // namespace

void argmax(const float* logits, int vocab, int rows, std::int32_t* ids, cudaStream_t stream) {
  require(vocab > 0 && rows > 0, "argmax: vocab and rows must be > 0");
  argmax_kernel<<<rows, kThreads, 0, stream>>>(logits, vocab, ids);
  check_launch("argmax");
}

}  // namespace nanoinfer::kernels
