#pragma once

// How attention() and kv_store() find a sequence's keys and values in a KV cache.
//
// A cache holds entries, one per token: [entries, kv_heads, head_dim], once for keys and once for
// values. A sequence's entries need not be contiguous. A side branch reads its prefix from the
// entries of the sequence it was forked from, and keeps its own tokens elsewhere (docs/SPEC.md
// §4.3). Only the
// address of a token changes, never the order of any sum, so a side branch gives the bits that the
// same tokens give in one piece.

#include <cstdint>

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// Where one sequence's tokens are:
//   token t < shared:                     entry shared_first + t  (read only)
//   shared <= t < shared + own_capacity:  entry own_first + (t - shared)
// A sequence that was not forked has shared = 0.
struct KvSequence {
  std::int32_t shared_first = 0;
  std::int32_t shared = 0;
  std::int32_t own_first = 0;
  std::int32_t own_capacity = 0;

  friend bool operator==(const KvSequence&, const KvSequence&) = default;
};

// One layer's keys (already rotated) and values. 8-byte aligned.
struct KvView {
  const Bf16* k = nullptr;
  const Bf16* v = nullptr;
};

}  // namespace nanoinfer::kernels
