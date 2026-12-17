#include "nanoinfer/kernels/rmsnorm.h"

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

// Part of the reduction order: changing it changes every trace.
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * kLanes;

__global__ void rmsnorm_kernel(const Bf16* x, const Bf16* __restrict__ weight, int hidden,
                               float eps, Bf16* y) {
  __shared__ float warp_sums[kWarps];
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * hidden;
  const int tid = threadIdx.x;

  float sum = 0.0f;
  for (int i = tid; i < hidden; i += kThreads) {
    const float v = to_float(x[row + i]);
    sum = fmaf(v, v, sum);
  }
  sum = warp_sum(sum);
  if (tid % kLanes == 0) warp_sums[tid / kLanes] = sum;
  __syncthreads();  // Also ends every read of other threads' x, so y may be x.
  sum = warp_sums[0];
  for (int w = 1; w < kWarps; ++w) sum += warp_sums[w];

  const float scale = 1.0f / sqrtf(sum / static_cast<float>(hidden) + eps);
  for (int i = tid; i < hidden; i += kThreads) {
    y[row + i] = to_bf16(to_float(weight[i]) * (to_float(x[row + i]) * scale));
  }
}

}  // namespace

void rmsnorm(const Bf16* x, const Bf16* weight, int hidden, int rows, float eps, Bf16* y,
             cudaStream_t stream) {
  require(hidden > 0 && rows > 0, "rmsnorm: hidden and rows must be > 0");
  rmsnorm_kernel<<<rows, kThreads, 0, stream>>>(x, weight, hidden, eps, y);
  check_launch("rmsnorm");
}

}  // namespace nanoinfer::kernels
