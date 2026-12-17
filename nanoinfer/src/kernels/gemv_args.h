#pragma once

#include "nanoinfer/kernels/gemv.h"

namespace nanoinfer::kernels {

// The argument checks of gemv(), for kernels that must check before their first launch.
// Throws std::invalid_argument.
void check_gemv_args(const Linear& a, const Bf16* x, int rows);

}  // namespace nanoinfer::kernels
