#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include "nanoinfer/kernels/fp8.h"

namespace nanoinfer::test_support {

// One row quantized by the rule of nanoinfer/kernels/fp8.h, on the host.
inline std::vector<kernels::Bf16> fp8_input_on_host(std::span<const kernels::Bf16> row) {
  std::uint16_t largest = 0;
  for (const kernels::Bf16 v : row) largest = std::max<std::uint16_t>(largest, v.bits & 0x7FFF);
  const kernels::Bf16 s = kernels::fp8_input_scale(kernels::Bf16{largest});
  std::vector<kernels::Bf16> y;
  for (const kernels::Bf16 v : row) y.push_back(kernels::fp8_input_value(v, s));
  return y;
}

}  // namespace nanoinfer::test_support
