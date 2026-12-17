#pragma once

// Causal grouped-query attention of a few query rows over a KV cache:
//   y[r, h] = sum over t <= positions[r] of softmax(q[r, h] . k[t] / sqrt(head_dim))[t] * v[t].
//
// The same kernel serves decode (one row per sequence) and prefill (up to kMaxRows consecutive
// positions of one sequence, whose keys and values are already in the cache).
//
// Determinism: a row's sums depend only on its position and the model's shapes.
//   - Dot product: each of 32 lanes adds its groups of 4 elements in order with fmaf(), then the
//     lanes are added with a fixed butterfly.
//   - Softmax: tokens are cut into chunks of 64 from token 0. Each chunk adds its weights
//     and weighted values in token order, relative to the chunk's own largest score. The chunks
//     are then rescaled to the largest score overall and added in chunk order.
//   - `max_len` sets only the grid size. Blocks past a row's position do nothing.

#include <cstddef>
#include <cstdint>

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

struct AttentionShape {
  int heads = 0;  // kv_heads times 1, 2, or 6: the ratios of the BF16 models.
  int kv_heads = 0;
  int head_dim = 0;  // A multiple of 32, at most 256.
};

// Keys (already rotated) and values of every sequence: [slots, capacity, kv_heads, head_dim].
struct KvView {
  const Bf16* k = nullptr;  // 8-byte aligned.
  const Bf16* v = nullptr;
  int capacity = 0;  // Tokens per slot.
};

// FP32 values of scratch that attention() needs.
std::size_t attention_scratch_size(const AttentionShape& s, int rows, int max_len);

// q, y: [rows, heads, head_dim]. slots, positions: [rows]: which sequence a row
// belongs to, and its position in it. Positions live on the device, so a captured CUDA graph can
// be replayed for the next token.
//
// max_len is an upper bound on position + 1 over the rows, at most kv.capacity. A row with a
// position outside [0, max_len) is filled with NaN, never computed over a truncated cache.
void attention(const AttentionShape& s, const Bf16* q, const KvView& kv, const std::int32_t* slots,
               const std::int32_t* positions, int rows, int max_len, float* scratch, Bf16* y,
               cudaStream_t stream);

}  // namespace nanoinfer::kernels
