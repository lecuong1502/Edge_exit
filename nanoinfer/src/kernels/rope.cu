#include "nanoinfer/kernels/rope.h"

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

__global__ void inv_freq_kernel(double theta, int head_dim, float* inv_freq) {
  const int i = threadIdx.x;
  inv_freq[i] = static_cast<float>(1.0 / pow(theta, static_cast<double>(2 * i) / head_dim));
}

// One block per (head, row), one thread per pair.
__global__ void rope_kernel(const Bf16* x, const std::int32_t* __restrict__ positions,
                            const float* __restrict__ inv_freq, int heads, int head_dim, Bf16* y) {
  const int row = blockIdx.y;
  const int head = blockIdx.x;
  const int i = threadIdx.x;
  const std::size_t at = (static_cast<std::size_t>(row) * heads + head) * head_dim;

  float sin_a, cos_a;
  sincosf(static_cast<float>(positions[row]) * inv_freq[i], &sin_a, &cos_a);
  const float a = to_float(x[at + i]);
  const float b = to_float(x[at + i + head_dim / 2]);
  y[at + i] = to_bf16(fmaf(a, cos_a, -(b * sin_a)));
  y[at + i + head_dim / 2] = to_bf16(fmaf(b, cos_a, a * sin_a));
}

void check_head_dim(int head_dim) {
  require(head_dim > 0 && head_dim % 2 == 0 && head_dim <= 2048,
          "rope: head_dim must be even and in [2, 2048]");
}

}  // namespace

void rope_inv_freq(double theta, int head_dim, float* inv_freq, cudaStream_t stream) {
  check_head_dim(head_dim);
  inv_freq_kernel<<<1, head_dim / 2, 0, stream>>>(theta, head_dim, inv_freq);
  check_launch("rope_inv_freq");
}

void rope(const Bf16* x, const std::int32_t* positions, const float* inv_freq, int rows, int heads,
          int head_dim, Bf16* y, cudaStream_t stream) {
  check_head_dim(head_dim);
  require(rows > 0 && heads > 0, "rope: rows and heads must be > 0");
  rope_kernel<<<dim3(heads, rows), head_dim / 2, 0, stream>>>(x, positions, inv_freq, heads,
                                                              head_dim, y);
  check_launch("rope");
}

}  // namespace nanoinfer::kernels
