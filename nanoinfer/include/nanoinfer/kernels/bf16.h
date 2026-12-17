#pragma once

// BF16 values and their exact conversions, the same on the host and on the device. CUDA-free.

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define NANOINFER_HOST_DEVICE __host__ __device__
#else
#define NANOINFER_HOST_DEVICE
#endif

namespace nanoinfer::kernels {

// Raw BF16 bits: the top half of an FP32. A struct, so bits are never mistaken for an integer.
struct Bf16 {
  std::uint16_t bits;
};

inline constexpr std::uint16_t kBf16NanBits = 0x7FC0;  // The quiet NaN.

// Exact.
NANOINFER_HOST_DEVICE inline float to_float(Bf16 v) {
  const std::uint32_t u = static_cast<std::uint32_t>(v.bits) << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

// Rounds to nearest, ties to even. Any NaN becomes kBf16NanBits.
NANOINFER_HOST_DEVICE inline Bf16 to_bf16(float f) {
  std::uint32_t u;
  memcpy(&u, &f, sizeof u);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return Bf16{kBf16NanBits};
  // Adding just under half a BF16 ulp, plus one if the kept part is odd, carries exactly when
  // rounding up is right. A carry out of the mantissa correctly bumps the exponent.
  return Bf16{static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16)};
}

}  // namespace nanoinfer::kernels
