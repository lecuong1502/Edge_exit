#pragma once

// A linear layer in any weight format the engine runs, so that the graphs and mlp() need not know
// which: gemv() picks the kernel of the format.

#include <variant>

#include "nanoinfer/kernels/gemv.h"
#include "nanoinfer/kernels/gemv_w3.h"
#include "nanoinfer/kernels/gemv_w4.h"

namespace nanoinfer::kernels {

using AnyLinear = std::variant<Linear, W4Linear, W3Linear>;

inline int in_features(const AnyLinear& a) {
  return std::visit([](const auto& l) { return l.in; }, a);
}
inline int out_features(const AnyLinear& a) {
  return std::visit([](const auto& l) { return l.out; }, a);
}

// gemv() of the layer's format, with BF16 output.
inline void gemv(const AnyLinear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream) {
  std::visit([&](const auto& l) { gemv(l, x, rows, y, stream); }, a);
}

}  // namespace nanoinfer::kernels
