#include "nanoinfer/kernels/gemv_w3.h"

#include <cstdint>

#include "gemv_args.h"
#include "gemv_quantized.cuh"

namespace nanoinfer::kernels {

// Not in an unnamed namespace: CUDA does not allow such types as arguments of a kernel template.
struct W3Weights {
  const std::uint32_t* words;
  const Bf16* scales;

  struct Row {
    const std::uint32_t* words;
    const Bf16* scales;
    // A chunk is 48 bits, so two chunks share three words: an even one starts at bit 0 of the
    // first, and an odd one at bit 16 of the second.
    __device__ __forceinline__ float chunk(int c, float* q) const {
      const int odd = c & 1;
      const std::uint32_t* p = words + c / 2 * 3 + odd;
      const std::uint32_t lo = p[0], hi = p[1];
      const std::uint32_t first = __funnelshift_r(lo, hi, 16 * odd);  // Bits 0 to 31 of 48.
      const std::uint32_t rest = hi >> (16 * odd);                    // From bit 32 on.
      unpack_8_ints<3>(first, 4, q);
      unpack_8_ints<3>(__funnelshift_r(first, rest, 24), 4, q + 8);
      return to_float(scales[c / (kIntGroupSize / kChunk)]);
    }
  };
  __device__ __forceinline__ Row row(int o, int in) const {
    const std::size_t first_group = static_cast<std::size_t>(o) * (in / kIntGroupSize);
    return {words + first_group * kW3WordsPerGroup, scales + first_group};
  }
};
static_assert(kChunk * 3 == 48 && kIntGroupSize % (2 * kChunk) == 0);

void check_gemv_args(const W3Linear& a, const Bf16* x, int rows) {
  check_gemv_int_args(a.in, a.out, x, rows);
}

void gemv(const W3Linear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream) {
  check_gemv_args(a, x, rows);
  launch_gemv_quantized(W3Weights{a.weight, a.scales}, a.bias, x, a.in, a.out, rows, y, stream);
  check_launch("W3 gemv");
}

}  // namespace nanoinfer::kernels
