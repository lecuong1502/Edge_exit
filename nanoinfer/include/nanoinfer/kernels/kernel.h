#pragma once

// What every kernel in this directory has in common (docs/SPEC.md §4.7).
//
// Rows. Kernels work on `rows` activation vectors at once, where a row is one (sequence,
// position) pair. In decode, the rows are the sequences of the static batch. In prefill, they are
// up to kMaxRows consecutive positions of one prompt. Both use the same kernels, so prefill is
// bitwise identical to feeding the prompt through decode one token at a time. QK-norm is the
// exception: there, RMSNorm takes each head of each pair as a row.
//
// Determinism (ADR-0003). The result for a row depends only on that row's inputs, its position,
// and the model's shapes. It never depends on `rows`, on the other rows, on the grid size, or on
// which SM runs a block:
//   - Every floating-point sum has a fixed order, set by compile-time constants and model shapes.
//     Each header states the order. Changing one of those constants changes every trace.
//   - No atomics.
//   - Multiply-adds are fused only where the code says fmaf(): kernels compile with -fmad=false,
//     so instantiations for different row counts cannot be contracted differently.
//   - Division and square root are IEEE-rounded. expf, logf, sincosf, and the like come from the
//     pinned CUDA 12.9 toolkit, compiled to sm_89 code at build time.
//
// Values. Activations between kernels are BF16, and arithmetic inside a kernel is FP32 unless its
// header says otherwise. Logits are FP32. NaN inputs give NaN outputs.
//
// Calls. A call checks its shapes (std::invalid_argument), launches on `stream`, and returns
// without waiting; std::runtime_error means the launch itself failed. All pointers are device
// pointers. Outputs must not overlap inputs unless the header allows it.

#include <cuda_runtime.h>

#include "nanoinfer/kernels/bf16.h"

namespace nanoinfer::kernels {

// The most rows one call to gemv(), mlp(), fp8_input(), or attention() takes: the static batch
// limit (SPEC §4.3).
inline constexpr int kMaxRows = 16;

}  // namespace nanoinfer::kernels
