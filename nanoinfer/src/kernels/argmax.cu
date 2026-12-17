#include "nanoinfer/kernels/argmax.h"

#include <climits>

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kWarps = 32;
constexpr int kThreads = kWarps * kLanes;

struct Best {
  float logit;
  int id;  // INT_MAX for "no logit seen", -1 for "saw a NaN".
};

__device__ __forceinline__ Best better(Best a, Best b) {
  if (a.id < 0 || b.id < 0) return {0.0f, -1};
  if (a.logit != b.logit) return a.logit > b.logit ? a : b;
  return a.id < b.id ? a : b;
}

// One block per row.
__global__ void argmax_kernel(const float* __restrict__ logits, int vocab,
                              std::int32_t* __restrict__ ids) {
  __shared__ Best warp_best[kWarps];
  const int tid = threadIdx.x, lane = tid % kLanes;
  const float* row = logits + static_cast<std::size_t>(blockIdx.x) * vocab;

  Best best{-INFINITY, INT_MAX};
  for (int i = tid; i < vocab; i += kThreads) {
    const float z = row[i];
    best = better(best, {z, isnan(z) ? -1 : i});
  }
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    best = better(best, {__shfl_xor_sync(0xFFFFFFFFu, best.logit, offset),
                         __shfl_xor_sync(0xFFFFFFFFu, best.id, offset)});
  }
  if (lane == 0) warp_best[tid / kLanes] = best;
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < kWarps; ++w) best = better(best, warp_best[w]);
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
