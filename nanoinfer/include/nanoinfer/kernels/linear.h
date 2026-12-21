#pragma once

// A linear layer in any weight format the engine runs, so that the graphs and mlp() need not know
// which: gemv() picks the kernel of the format.

#include <variant>

#include "nanoinfer/kernels/fp8_input.h"
#include "nanoinfer/kernels/gemv.h"
#include "nanoinfer/kernels/gemv_fp8.h"
#include "nanoinfer/kernels/gemv_w3.h"
#include "nanoinfer/kernels/gemv_w4.h"

namespace nanoinfer::kernels {

using AnyLinear = std::variant<Linear, W4Linear, W3Linear, Fp8Linear>;

inline int in_features(const AnyLinear& a) {
  return std::visit([](const auto& l) { return l.in; }, a);
}
inline int out_features(const AnyLinear& a) {
  return std::visit([](const auto& l) { return l.out; }, a);
}

// Whether the layer reads a quantized input. If so, its input must go through fp8_input() before
// gemv(), once for all the layers that read it.
inline bool quantizes_input(const AnyLinear& a) { return std::holds_alternative<Fp8Linear>(a); }

// gemv() of the layer's format, with BF16 output. An FP8 layer's x must be quantized already.
inline void gemv(const AnyLinear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream) {
  std::visit([&](const auto& l) { gemv(l, x, rows, y, stream); }, a);
}

}  // namespace nanoinfer::kernels
