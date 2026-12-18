#include "nanoinfer/kernels/sample.h"

#include <climits>
#include <cmath>
#include <cstdint>

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

constexpr int kWarps = 32;
constexpr int kThreads = kWarps * kLanes;  // Part of the summation order: do not change.

struct Best {
  float logit;
  int id;  // INT_MAX for "no logit seen", -1 for "saw a NaN".
};

__device__ __forceinline__ Best better(Best a, Best b) {
  if (a.id < 0 || b.id < 0) return {0.0f, -1};
  if (a.logit != b.logit) return a.logit > b.logit ? a : b;
  return a.id < b.id ? a : b;
}

// An unsigned key in the order of the floats (NaN excluded), with -0 and +0 equal.
__device__ __forceinline__ std::uint32_t order_key(float x) {
  const std::uint32_t b = __float_as_uint(x + 0.0f);  // -0 + 0 = +0.
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int kBuckets = 16;  // Thresholds tried per pass of the threshold search.

// Shared state of one block, which handles one row.
struct Block {
  float warp_float[kWarps];
  int warp_int[kWarps];
  Best warp_best[kWarps];
  float bucket_float[kWarps][kBuckets];
  int bucket_int[kWarps][kBuckets];
  double warp_mass[kWarps];        // The CDF: each warp's sum of kept weights over its range.
  double warp_before[kWarps + 1];  // Exclusive prefix of warp_mass, in warp order.
  int warp_last[kWarps];           // The last kept token of each warp's range, or -1.
  int token;
};

// Sums one value per thread with a fixed tree; every thread gets the result.
template <typename T>
__device__ T block_sum(T v, T* warp_vals) {
  const int tid = threadIdx.x;
  v = warp_sum(v);
  __syncthreads();  // warp_vals may still be read by the previous call.
  if (tid % kLanes == 0) warp_vals[tid / kLanes] = v;
  __syncthreads();
  return warp_sum(warp_vals[tid % kLanes]);  // kWarps == kLanes.
}
static_assert(kWarps == kLanes, "block_sum reads one warp value per lane");

__device__ Best block_best(Best b, Best* warp_best) {
  const int tid = threadIdx.x;
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    b = better(b, {__shfl_xor_sync(0xFFFFFFFFu, b.logit, offset),
                   __shfl_xor_sync(0xFFFFFFFFu, b.id, offset)});
  }
  __syncthreads();
  if (tid % kLanes == 0) warp_best[tid / kLanes] = b;
  __syncthreads();
  b = warp_best[tid % kLanes];
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    b = better(b, {__shfl_xor_sync(0xFFFFFFFFu, b.logit, offset),
                   __shfl_xor_sync(0xFFFFFFFFu, b.id, offset)});
  }
  return b;
}

// Per-bucket totals over the block: thread t adds its values in order, then each bucket's warp
// sums are added with a fixed tree and the warps in order. Every thread gets all totals.
template <typename T>
__device__ void block_bucket_sums(T (&acc)[kBuckets], T (&warp_vals)[kWarps][kBuckets]) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int b = 0; b < kBuckets; ++b) acc[b] = warp_sum(acc[b]);
  __syncthreads();
  if (tid % kLanes == 0) {
#pragma unroll
    for (int b = 0; b < kBuckets; ++b) warp_vals[tid / kLanes][b] = acc[b];
  }
  __syncthreads();
#pragma unroll
  for (int b = 0; b < kBuckets; ++b) {
    T total = 0;
    for (int w = 0; w < kWarps; ++w) total += warp_vals[w][b];
    acc[b] = total;
  }
}

// The largest t in [lo, hi] for which pass(t) holds, given that pass(lo) holds and that pass
// only gets harder as t grows; pass gets the total of `value(i)` over the tokens with key >= t.
// Each round splits [lo, hi] into kBuckets buckets of 2^shift keys and totals each bucket. The
// total at a bucket's start is `above` (the keys above hi, from earlier rounds) plus the buckets
// from the top one down to it, so at most 8 rounds cover 32-bit keys.
template <typename T, typename Value, typename Pass>
__device__ std::uint32_t search(std::uint32_t lo, std::uint32_t hi, const std::uint32_t* key,
                                int vocab, Value value, Pass pass,
                                T (&warp_vals)[kWarps][kBuckets]) {
  T above = 0;
  while (lo < hi) {
    const std::uint64_t span = std::uint64_t{hi} - lo + 1;
    int shift = 0;
    while ((std::uint64_t{kBuckets} << shift) < span) ++shift;
    T acc[kBuckets] = {};
    for (int i = threadIdx.x; i < vocab; i += kThreads) {
      if (key[i] < lo || key[i] > hi) continue;
      const std::uint32_t b = (key[i] - lo) >> shift;  // At most kBuckets - 1.
      const T v = value(i);
#pragma unroll
      for (int j = 0; j < kBuckets; ++j) acc[j] += (b == static_cast<std::uint32_t>(j)) ? v : T{0};
    }
    block_bucket_sums(acc, warp_vals);
    // Bucket 0 starts at lo, which passes; rounding in a new split must not undo that.
    T at_least = above;
    int best = 0;
    for (int j = kBuckets - 1; j >= 1; --j) {
      const std::uint64_t t = lo + (std::uint64_t{static_cast<std::uint32_t>(j)} << shift);
      if (pass(at_least + acc[j]) && t <= hi) {
        best = j;
        break;
      }
      at_least += acc[j];  // Bucket j lies above the chosen one.
    }
    above = at_least;
    const std::uint64_t new_lo = lo + (std::uint64_t{static_cast<std::uint32_t>(best)} << shift);
    const std::uint64_t new_hi = new_lo + (std::uint64_t{1} << shift) - 1;
    lo = static_cast<std::uint32_t>(new_lo);
    hi = static_cast<std::uint32_t>(new_hi < hi ? new_hi : hi);
  }
  return lo;
}

__global__ void __launch_bounds__(kThreads)
    sample_kernel(const float* __restrict__ logits, int vocab,
                  const SamplingParams* __restrict__ params, const SamplerKey* __restrict__ keys,
                  const float* __restrict__ logsumexp, float* __restrict__ scratch,
                  SampleOutputs out) {
  __shared__ Block sh;
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid / kLanes, lane = tid % kLanes;
  const float* z = logits + static_cast<std::size_t>(row) * vocab;
  // Scratch: the weights, then the order keys of z', of every row.
  float* e = scratch + static_cast<std::size_t>(row) * vocab;
  std::uint32_t* key =
      reinterpret_cast<std::uint32_t*>(scratch + static_cast<std::size_t>(gridDim.x) * vocab) +
      static_cast<std::size_t>(row) * vocab;
  const SamplingParams p = params[row];

  Best best{-INFINITY, INT_MAX};
  for (int i = tid; i < vocab; i += kThreads) best = better(best, {z[i], isnan(z[i]) ? -1 : i});
  best = block_best(best, sh.warp_best);

  auto finish = [&](int token, int kept) {
    if (tid != 0) return;
    out.ids[row] = token;
    if (out.kept != nullptr) out.kept[row] = kept;
    if (out.logprobs != nullptr) out.logprobs[row] = token < 0 ? NAN : z[token] - logsumexp[row];
  };
  if (best.id < 0 || best.logit == -INFINITY) return finish(-1, 0);
  if (p.temperature == 0.0f) return finish(best.id, 1);

  // Scaled logits z' = z / T, and weights exp(z' - max z'). Division is monotone, so the largest
  // z' is the largest z divided by T.
  const float top = best.logit / p.temperature;
  for (int i = tid; i < vocab; i += kThreads) {
    const float scaled = z[i] / p.temperature;
    e[i] = expf(scaled - top);
    key[i] = order_key(scaled);
  }
  __syncthreads();
  const std::uint32_t top_key = order_key(top);

  // Top-k: the largest threshold that keeps at least k tokens, which is the k-th largest z'.
  std::uint32_t threshold = 0;
  if (p.top_k > 0 && p.top_k < vocab) {
    threshold = search<int>(
        0, top_key, key, vocab, [](int) { return 1; }, [&](int count) { return count >= p.top_k; },
        sh.bucket_int);
  }
  // Top-p: the largest threshold whose mass is at least top_p of the mass top-k kept.
  if (p.top_p < 1.0f) {
    float mass = 0.0f;
    for (int i = tid; i < vocab; i += kThreads) {
      if (key[i] >= threshold) mass += e[i];
    }
    const float need = p.top_p * block_sum(mass, sh.warp_float);
    threshold = search<float>(
        threshold, top_key, key, vocab, [&](int i) { return e[i]; },
        [&](float at_least) { return at_least >= need; }, sh.bucket_float);
  }
  int kept = 0;
  for (int i = tid; i < vocab; i += kThreads) kept += key[i] >= threshold;
  kept = block_sum(kept, sh.warp_int);

  // The inverse CDF in token-ID order, in FP64. Warp w owns a contiguous range of the row, read
  // 32 tokens at a time. The draw first picks a warp range by the ranges' totals (each lane's
  // strided sum, then a fixed tree), then a group of 32 within it by the groups' sums in order,
  // then a lane in order.
  const int per_warp = (vocab + kWarps - 1) / kWarps;
  const int begin = min(vocab, warp * per_warp), end = min(vocab, begin + per_warp);
  auto group_weight = [&](int first) {  // This lane's kept weight in the group of 32 at `first`.
    const int i = first + lane;
    return (i < end && key[i] >= threshold) ? double{e[i]} : 0.0;
  };
  double mass = 0.0;
  int last_kept = -1;
  for (int first = begin; first < end; first += kLanes) {
    const double w = group_weight(first);
    mass += w;
    if (w > 0.0) last_kept = first + lane;
  }
  mass = warp_sum(mass);
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    last_kept = max(last_kept, __shfl_xor_sync(0xFFFFFFFFu, last_kept, offset));
  }
  if (lane == 0) {
    sh.warp_mass[warp] = mass;
    sh.warp_last[warp] = last_kept;
  }
  __syncthreads();
  if (tid == 0) {
    double before = 0.0;
    sh.token = -1;
    for (int w = 0; w < kWarps; ++w) {
      sh.warp_before[w] = before;
      before += sh.warp_mass[w];
      // If rounding puts the draw at the total, it takes the last kept token of the row.
      if (sh.warp_last[w] >= 0) sh.token = sh.warp_last[w];
    }
    sh.warp_before[kWarps] = before;
  }
  __syncthreads();
  const double target = double{sampler_uniform(keys[row])} * sh.warp_before[kWarps];
  if (sh.warp_mass[warp] > 0.0 && sh.warp_before[warp] <= target &&
      target < sh.warp_before[warp + 1]) {
    // Only one warp's range holds the draw. Find its group of 32, then its lane.
    double acc = sh.warp_before[warp];
    int token = last_kept;  // If rounding leaves the draw past this range's last weight.
    for (int first = begin; first < end; first += kLanes) {
      const double w = group_weight(first);
      const double group = warp_sum(w);
      if (acc + group > target) {
        // Lane by lane, in order: lane 0 holds every weight after the shuffles below.
        double run = acc;
        int found = -1;
        for (int l = 0; l < kLanes; ++l) {
          const double wl = __shfl_sync(0xFFFFFFFFu, w, l);
          if (found < 0 && wl > 0.0) {
            run += wl;
            if (run > target) found = first + l;
          }
        }
        if (found >= 0) token = found;
        break;
      }
      acc += group;
    }
    if (lane == 0) sh.token = token;
  }
  __syncthreads();
  finish(sh.token, kept);
}

}  // namespace

std::size_t sample_scratch_size(int vocab, int rows) {
  return 2 * static_cast<std::size_t>(vocab) * rows;  // Weights, and order keys.
}

void sample(const float* logits, int vocab, int rows, const SamplingParams* params,
            const SamplerKey* keys, const float* logsumexp, float* scratch,
            const SampleOutputs& out, cudaStream_t stream) {
  require(vocab >= 1 && rows >= 1, "sample: vocab and rows must be at least 1");
  require(out.ids != nullptr, "sample: needs somewhere to write the tokens");
  require(out.logprobs == nullptr || logsumexp != nullptr,
          "sample: logprobs need the logsumexp of each row");
  sample_kernel<<<rows, kThreads, 0, stream>>>(logits, vocab, params, keys, logsumexp, scratch,
                                               out);
  check_launch("sample");
}

}  // namespace nanoinfer::kernels
