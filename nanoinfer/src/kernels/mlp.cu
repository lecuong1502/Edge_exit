#include "nanoinfer/kernels/mlp.h"

#include "common.cuh"
#include "gemv_args.h"

namespace nanoinfer::kernels {

namespace {

constexpr int kThreads = 256;

// gate[i] = silu(gate[i]) * up[i], with silu(g) = g / (1 + exp(-g)).
__global__ void gate_kernel(Bf16* __restrict__ gate, const Bf16* __restrict__ up, int n) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  const float g = to_float(gate[i]);
  gate[i] = to_bf16(g / (1.0f + expf(-g)) * to_float(up[i]));
}

}  // namespace

std::size_t mlp_scratch_size(const MlpWeights& w, int rows) {
  return 2 * static_cast<std::size_t>(rows) * out_features(w.gate);
}

void mlp(const MlpWeights& w, const Bf16* x, int rows, Bf16* scratch, Bf16* y,
         cudaStream_t stream) {
  const int hidden = in_features(w.gate), inter = out_features(w.gate);
  require(in_features(w.up) == hidden && out_features(w.up) == inter,
          "mlp: gate and up shapes differ");
  require(in_features(w.down) == inter && out_features(w.down) == hidden,
          "mlp: down must map intermediate back to hidden");
  auto check = [rows](const AnyLinear& a, const Bf16* in) {
    std::visit([&](const auto& l) { check_gemv_args(l, in, rows); }, a);
  };
  check(w.gate, x);
  check(w.up, x);
  check(w.down, scratch);
  const int n = rows * inter;
  Bf16* gate = scratch;
  Bf16* up = scratch + n;
  gemv(w.gate, x, rows, gate, stream);
  gemv(w.up, x, rows, up, stream);
  gate_kernel<<<div_ceil(n, kThreads), kThreads, 0, stream>>>(gate, up, n);
  check_launch("mlp gate");
  gemv(w.down, gate, rows, y, stream);
}

}  // namespace nanoinfer::kernels
