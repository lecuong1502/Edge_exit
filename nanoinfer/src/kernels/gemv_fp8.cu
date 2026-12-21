#include "nanoinfer/kernels/gemv_fp8.h"

#include <cstdint>

#include "gemv_args.h"
#include "gemv_quantized.cuh"

namespace nanoinfer::kernels {

// Not in an unnamed namespace: CUDA does not allow such types as arguments of a kernel template.
struct Fp8Weights {
  const Fp8* weight;
  const Bf16* scales;

  struct Row {
    const uint4* chunks;
    float scale;
    __device__ __forceinline__ float chunk(int c, float* w) const {
      const uint4 u = chunks[c];
      unpack(u.x, w);
      unpack(u.y, w + 4);
      unpack(u.z, w + 8);
      unpack(u.w, w + 12);
      return scale;
    }
    __device__ __forceinline__ static void unpack(std::uint32_t word, float* w) {
#pragma unroll
      for (int j = 0; j < 4; ++j) w[j] = to_float(Fp8{static_cast<std::uint8_t>(word >> (8 * j))});
    }
  };
  __device__ __forceinline__ Row row(int o, int in) const {
    return {reinterpret_cast<const uint4*>(weight + static_cast<std::size_t>(o) * in),
            to_float(scales[o])};
  }
};
static_assert(kChunk == sizeof(uint4), "a chunk is the uint4 it is loaded as");
static_assert(kFp8InputMultiple == kChunk);

void check_gemv_args(const Fp8Linear& a, const Bf16* x, int rows) {
  require(a.in > 0 && a.in % kFp8InputMultiple == 0,
          "gemv: `in` of an FP8 layer must be a positive multiple of 16");
  check_quantized_gemv_args(a.out, x, rows);
  require(reinterpret_cast<std::uintptr_t>(a.weight) % 16 == 0,
          "gemv: FP8 weights must be 16-byte aligned");
}

void gemv(const Fp8Linear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream) {
  check_gemv_args(a, x, rows);
  launch_gemv_quantized(Fp8Weights{a.weight, a.scales}, a.bias, x, a.in, a.out, rows, y, stream);
  check_launch("FP8 gemv");
}

}  // namespace nanoinfer::kernels
