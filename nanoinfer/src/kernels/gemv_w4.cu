#include "nanoinfer/kernels/gemv_w4.h"

#include <cstdint>

#include "gemv_args.h"
#include "gemv_int.cuh"

namespace nanoinfer::kernels {

// Not in an unnamed namespace: CUDA does not allow such types as arguments of a kernel template.
struct W4Weights {
  const std::uint32_t* words;
  const W4Group* groups;

  struct Row {
    const uint2* words;  // One per chunk.
    const W4Group* groups;
    __device__ __forceinline__ float chunk(int c, float* q) const {
      const W4Group group = groups[c / (kW4GroupSize / kIntChunk)];
      const uint2 w = words[c];
      unpack_8_ints<4>(w.x, 8 + group.zero, q);
      unpack_8_ints<4>(w.y, 8 + group.zero, q + 8);
      return to_float(group.scale);
    }
  };
  __device__ __forceinline__ Row row(int o, int in) const {
    return {reinterpret_cast<const uint2*>(words) + static_cast<std::size_t>(o) * (in / kIntChunk),
            groups + static_cast<std::size_t>(o) * (in / kW4GroupSize)};
  }
};
static_assert(kIntChunk == 2 * kW4InputsPerWord, "a chunk is the uint2 it is loaded as");

void check_gemv_args(const W4Linear& a, const Bf16* x, int rows) {
  require(a.in > 0 && a.in % kW4GroupSize == 0,
          "gemv: `in` of a W4 layer must be a positive multiple of 128");
  require(a.out > 0, "gemv: `out` must be > 0");
  require(rows >= 1 && rows <= kMaxRows, "gemv: rows must be in [1, kMaxRows]");
  require(reinterpret_cast<std::uintptr_t>(a.weight) % 8 == 0 &&
              reinterpret_cast<std::uintptr_t>(x) % 16 == 0,
          "gemv: W4 weights must be 8-byte aligned, and x 16-byte aligned");
}

void gemv(const W4Linear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream) {
  check_gemv_args(a, x, rows);
  launch_gemv_int(W4Weights{a.weight, a.groups}, a.bias, x, a.in, a.out, rows, y, stream);
  check_launch("W4 gemv");
}

}  // namespace nanoinfer::kernels
