#include "nanoinfer/kernels/attention.h"

#include <cmath>
#include <cstdint>

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

// Both constants are part of the reduction order: changing either changes every trace.
constexpr int kChunk = 64;  // Tokens per chunk.
constexpr int kGroup = 4;   // BF16 values per 8-byte load.

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * kLanes;
constexpr int kMaxHeadDim = 256;

// Partial results of one chunk for one (row, head), in scratch:
//   stats [rows, heads, chunks, 2]:         the largest score, and the sum of weights
//   sums  [rows, heads, chunks, head_dim]:  the weighted sum of values
// where a token's weight is exp(score - the chunk's largest score).
struct Partials {
  float* stats;
  float* sums;
  int chunks;
};

// One block per (chunk, KV head, row). It serves all Group query heads that share the KV head, so
// each key and value is read once per row.
template <int Group>
__global__ void chunk_kernel(const Bf16* __restrict__ q, KvView kv,
                             const std::int32_t* __restrict__ slots,
                             const std::int32_t* __restrict__ positions, AttentionShape s,
                             int max_len, float scale, Partials out) {
  const int chunk = blockIdx.x, kv_head = blockIdx.y, row = blockIdx.z;
  const int position = positions[row];
  if (position < 0 || position >= max_len) return;  // merge_kernel writes the NaNs.
  const int first = chunk * kChunk;
  const int n = min(kChunk, position + 1 - first);
  if (n <= 0) return;

  __shared__ float query[Group][kMaxHeadDim];
  __shared__ float weight[Group][kChunk];  // Scores first, then weights.
  __shared__ float top[Group];
  const int tid = threadIdx.x, warp = tid / kLanes, lane = tid % kLanes;
  const int dim = s.head_dim;

  const Bf16* q_row = q + (static_cast<std::size_t>(row) * s.heads + kv_head * Group) * dim;
  for (int i = tid; i < Group * dim; i += kThreads) query[i / dim][i % dim] = to_float(q_row[i]);
  __syncthreads();

  const std::size_t stride = static_cast<std::size_t>(s.kv_heads) * dim;  // One token.
  const std::size_t origin =
      (static_cast<std::size_t>(slots[row]) * kv.capacity + first) * stride + kv_head * dim;

  // Scores: each warp takes every kWarps-th token.
  for (int t = warp; t < n; t += kWarps) {
    const Bf16* key = kv.k + origin + t * stride;
    float acc[Group] = {};
    for (int i = lane * kGroup; i < dim; i += kLanes * kGroup) {
      const uint2 u = *reinterpret_cast<const uint2*>(key + i);
      const float k[kGroup] = {
          to_float(Bf16{static_cast<std::uint16_t>(u.x & 0xFFFFu)}),
          to_float(Bf16{static_cast<std::uint16_t>(u.x >> 16)}),
          to_float(Bf16{static_cast<std::uint16_t>(u.y & 0xFFFFu)}),
          to_float(Bf16{static_cast<std::uint16_t>(u.y >> 16)}),
      };
#pragma unroll
      for (int g = 0; g < Group; ++g) {
#pragma unroll
        for (int j = 0; j < kGroup; ++j) acc[g] = fmaf(query[g][i + j], k[j], acc[g]);
      }
    }
#pragma unroll
    for (int g = 0; g < Group; ++g) {
      const float score = warp_sum(acc[g]) * scale;
      if (lane == 0) weight[g][t] = score;
    }
  }
  __syncthreads();

  // Weights, relative to the chunk's largest score.
  if (tid < Group) {
    float m = -INFINITY;
    for (int t = 0; t < n; ++t) m = fmaxf(m, weight[tid][t]);
    top[tid] = m;
  }
  __syncthreads();
  if (tid < n) {
#pragma unroll
    for (int g = 0; g < Group; ++g) weight[g][tid] = expf(weight[g][tid] - top[g]);
  }
  __syncthreads();

  auto index = [&](int g) {
    return (static_cast<std::size_t>(row) * s.heads + kv_head * Group + g) * out.chunks + chunk;
  };
  if (tid < Group) {
    float sum = 0.0f;
    for (int t = 0; t < n; ++t) sum += weight[tid][t];
    out.stats[2 * index(tid)] = top[tid];
    out.stats[2 * index(tid) + 1] = sum;
  }
  for (int d = tid; d < dim; d += kThreads) {
    float acc[Group] = {};
    for (int t = 0; t < n; ++t) {
      const float v = to_float(kv.v[origin + t * stride + d]);
#pragma unroll
      for (int g = 0; g < Group; ++g) acc[g] = fmaf(weight[g][t], v, acc[g]);
    }
#pragma unroll
    for (int g = 0; g < Group; ++g) out.sums[index(g) * dim + d] = acc[g];
  }
}
static_assert(kChunk <= kThreads, "each token's weight is computed by its own thread");

// One block per (head, row): adds the chunks and normalizes.
__global__ void merge_kernel(Partials in, const std::int32_t* __restrict__ positions,
                             AttentionShape s, int max_len, Bf16* __restrict__ y) {
  const int head = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const int dim = s.head_dim;
  const std::size_t head_row = static_cast<std::size_t>(row) * s.heads + head;
  const int position = positions[row];
  if (position < 0 || position >= max_len) {
    for (int d = tid; d < dim; d += kThreads) y[head_row * dim + d] = Bf16{0x7FC0};
    return;
  }
  const int chunks = position / kChunk + 1;
  float* stats = in.stats + 2 * head_row * in.chunks;
  const float* sums = in.sums + head_row * in.chunks * dim;

  // The largest score of all chunks (a maximum has no rounding, so its order is free).
  __shared__ float warp_top[kWarps];
  float top = -INFINITY;
  for (int c = tid; c < chunks; c += kThreads) top = fmaxf(top, stats[2 * c]);
  top = warp_max(top);
  if (tid % kLanes == 0) warp_top[tid / kLanes] = top;
  __syncthreads();
  for (int w = 0; w < kWarps; ++w) top = fmaxf(top, warp_top[w]);

  // Turn each chunk's largest score into its scale factor, in place.
  for (int c = tid; c < chunks; c += kThreads) stats[2 * c] = expf(stats[2 * c] - top);
  __syncthreads();

  float total = 0.0f;
  for (int c = 0; c < chunks; ++c) total = fmaf(stats[2 * c], stats[2 * c + 1], total);
  for (int d = tid; d < dim; d += kThreads) {
    float acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
      acc = fmaf(stats[2 * c], sums[static_cast<std::size_t>(c) * dim + d], acc);
    }
    y[head_row * dim + d] = to_bf16(acc / total);
  }
}

}  // namespace

std::size_t attention_scratch_size(const AttentionShape& s, int rows, int max_len) {
  return static_cast<std::size_t>(rows) * s.heads * div_ceil(max_len, kChunk) * (2 + s.head_dim);
}

void attention(const AttentionShape& s, const Bf16* q, const KvView& kv, const std::int32_t* slots,
               const std::int32_t* positions, int rows, int max_len, float* scratch, Bf16* y,
               cudaStream_t stream) {
  require(s.kv_heads > 0 && s.heads > 0 && s.heads % s.kv_heads == 0,
          "attention: heads must be a multiple of kv_heads");
  require(s.head_dim > 0 && s.head_dim % kLanes == 0 && s.head_dim <= kMaxHeadDim,
          "attention: head_dim must be a multiple of 32, at most 256");
  require(rows >= 1 && rows <= kMaxRows, "attention: rows must be in [1, kMaxRows]");
  require(max_len >= 1 && max_len <= kv.capacity, "attention: max_len must be in [1, kv.capacity]");
  require(reinterpret_cast<std::uintptr_t>(kv.k) % sizeof(uint2) == 0,
          "attention: keys must be 8-byte aligned");

  const int chunks = div_ceil(max_len, kChunk);
  const Partials partials{
      .stats = scratch,
      .sums = scratch + 2 * static_cast<std::size_t>(rows) * s.heads * chunks,
      .chunks = chunks,
  };
  const float scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));  // IEEE on any host.
  const dim3 grid(chunks, s.kv_heads, rows);
  auto run_chunks = [&]<int Group>() {
    chunk_kernel<Group>
        <<<grid, kThreads, 0, stream>>>(q, kv, slots, positions, s, max_len, scale, partials);
  };
  switch (s.heads / s.kv_heads) {
    case 1:
      run_chunks.operator()<1>();
      break;
    case 2:
      run_chunks.operator()<2>();
      break;
    case 4:
      run_chunks.operator()<4>();
      break;
    case 6:
      run_chunks.operator()<6>();
      break;
    case 8:
      run_chunks.operator()<8>();
      break;
    default:
      require(false, "attention: heads / kv_heads must be 1, 2, 4, 6, or 8");
  }
  check_launch("attention");
  merge_kernel<<<dim3(s.heads, rows), kThreads, 0, stream>>>(partials, positions, s, max_len, y);
  check_launch("attention merge");
}

}  // namespace nanoinfer::kernels
