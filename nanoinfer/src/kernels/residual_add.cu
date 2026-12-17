#include "nanoinfer/kernels/residual_add.h"

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kThreads = 256;

__global__ void residual_add_kernel(const Bf16* residual, const Bf16* x, int n, Bf16* y) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i < n) y[i] = to_bf16(to_float(residual[i]) + to_float(x[i]));
}

}  // namespace

void residual_add(const Bf16* residual, const Bf16* x, int hidden, int rows, Bf16* y,
                  cudaStream_t stream) {
  require(hidden > 0 && rows > 0, "residual_add: hidden and rows must be > 0");
  const int n = rows * hidden;
  residual_add_kernel<<<div_ceil(n, kThreads), kThreads, 0, stream>>>(residual, x, n, y);
  check_launch("residual_add");
}

}  // namespace nanoinfer::kernels
