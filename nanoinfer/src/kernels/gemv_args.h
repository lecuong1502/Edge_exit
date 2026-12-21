#pragma once

#include "nanoinfer/kernels/gemv.h"
#include "nanoinfer/kernels/gemv_fp8.h"
#include "nanoinfer/kernels/gemv_w3.h"
#include "nanoinfer/kernels/gemv_w4.h"

namespace nanoinfer::kernels {

// The argument checks of gemv(), for kernels that must check before their first launch.
// Throws std::invalid_argument.
void check_gemv_args(const Linear& a, const Bf16* x, int rows);
void check_gemv_args(const W4Linear& a, const Bf16* x, int rows);
void check_gemv_args(const W3Linear& a, const Bf16* x, int rows);
void check_gemv_args(const Fp8Linear& a, const Bf16* x, int rows);

}  // namespace nanoinfer::kernels
