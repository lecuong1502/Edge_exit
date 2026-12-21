#pragma once

// A linear layer in any weight format the engine runs. gemv() picks the kernel of the format, so
// the graphs and mlp() need not know it. They must only call quantize_input() on each input first.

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

// Whether the layer reads a quantized input, as FP8 layers do. If so, its input must be quantized
// before gemv(), once for all the layers that read it.
inline bool quantizes_input(const AnyLinear& a) { return std::holds_alternative<Fp8Linear>(a); }

// Quantizes x: [rows, in] in place if the layer reads a quantized input; otherwise does nothing.
inline void quantize_input(const AnyLinear& a, Bf16* x, int rows, cudaStream_t stream) {
  if (quantizes_input(a)) fp8_input(x, in_features(a), rows, x, stream);
}

// gemv() of the layer's format, with BF16 output. An FP8 layer's x must be quantized already.
inline void gemv(const AnyLinear& a, const Bf16* x, int rows, Bf16* y, cudaStream_t stream) {
  std::visit([&](const auto& l) { gemv(l, x, rows, y, stream); }, a);
}

}  // namespace nanoinfer::kernels
