#include "nanoinfer/kernels/fp8_input.h"

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * kLanes;

// One block per row.
__global__ void fp8_input_kernel(const Bf16* x, int in, Bf16* y) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * in;
  // The bits of |x| are ordered as the values are, with infinity above them and NaN above that. So
  // an integer maximum also finds a NaN, which fmaxf() would drop.
  int bits = 0;
  for (int i = threadIdx.x; i < in; i += kThreads) bits = max(bits, x[row + i].bits & 0x7FFF);
  __shared__ int warp_bits[kWarps];
  bits = warp_max(bits);
  if (threadIdx.x % kLanes == 0) warp_bits[threadIdx.x / kLanes] = bits;
  __syncthreads();  // Also ends every read for the maximum before y, which may be x, is written.
  for (int w = 0; w < kWarps; ++w) bits = max(bits, warp_bits[w]);

  const Bf16 s = fp8_input_scale(Bf16{static_cast<std::uint16_t>(bits)});
  for (int i = threadIdx.x; i < in; i += kThreads) y[row + i] = fp8_input_value(x[row + i], s);
}

}  // namespace

void fp8_input(const Bf16* x, int in, int rows, Bf16* y, cudaStream_t stream) {
  require(in > 0, "fp8_input: `in` must be > 0");
  require(rows >= 1 && rows <= kMaxRows, "fp8_input: rows must be in [1, kMaxRows]");
  fp8_input_kernel<<<rows, kThreads, 0, stream>>>(x, in, y);
  check_launch("fp8_input");
}

}  // namespace nanoinfer::kernels
