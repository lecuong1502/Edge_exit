#pragma once

// Writes one key or value row per token into the KV cache that attention() reads:
//   cache[entry of token positions[r] of sequences[r]] = x[r].
//
// Determinism: an exact copy, with no arithmetic. No two rows may name the same entry.

#include <cstdint>

#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/kernels/kv_layout.h"

namespace nanoinfer::kernels {

// x: [rows, width] with width = kv_heads * head_dim; cache: [entries, width]. sequences,
// positions: [rows], as in attention(). Call once for keys and once for values.
//
// A row is written only into its sequence's own entries. One whose position is shared with the
// sequence it was forked from, or past its own entries, is dropped, so a side branch can never
// change another sequence; attention() gives NaN for a position past its own entries.
void kv_store(const Bf16* x, int width, const KvSequence* sequences, const std::int32_t* positions,
              int rows, Bf16* cache, cudaStream_t stream);

}  // namespace nanoinfer::kernels
