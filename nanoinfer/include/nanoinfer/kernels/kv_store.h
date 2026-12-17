#pragma once

// Writes one key or value row per token into the KV cache that attention() reads:
//   cache[slots[r], positions[r]] = x[r].
//
// Determinism: an exact copy, with no arithmetic. No two rows may name the same (slot, position).

#include <cstdint>

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// x: [rows, width] with width = kv_heads * head_dim; cache: [slots, capacity, width], the layout of
// KvView. slots, positions: [rows], as in attention(). Call once for keys and once for values.
// A row whose position is outside [0, capacity) is dropped: attention() gives NaN for it.
void kv_store(const Bf16* x, int width, const std::int32_t* slots, const std::int32_t* positions,
              int rows, int capacity, Bf16* cache, cudaStream_t stream);

}  // namespace nanoinfer::kernels
