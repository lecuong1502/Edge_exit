#include "nanoinfer/kernels/softmax_entropy.h"

#include "common.cuh"

namespace nanoinfer::kernels {

namespace {

// All part of the reduction order: changing one changes every trace.
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * kLanes;
constexpr int kPerThread = 8;
constexpr int kChunk = kThreads * kPerThread;

// The numbers kept per chunk, as scratch [rows, chunks, 3].
// kTop is the largest logit itself, before the temperature divides it.
enum : int { kTop = 0, kSum = 1, kWeighted = 2, kNumStats = 3 };

// One block per (chunk, row).
__global__ void chunk_kernel(const float* __restrict__ logits, int vocab, int chunks,
                             float temperature, double* __restrict__ stats) {
  __shared__ float warp_top[kWarps];
  __shared__ double warp_s[kWarps], warp_t[kWarps];
  const int tid = threadIdx.x, warp = tid / kLanes, lane = tid % kLanes;
  const int first = blockIdx.x * kChunk + tid;
  const float* row = logits + static_cast<std::size_t>(blockIdx.y) * vocab;

  float z[kPerThread];
  float top = -INFINITY;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int at = first + i * kThreads;
    z[i] = at < vocab ? row[at] : -INFINITY;
    top = fmaxf(top, z[i]);
  }
  top = warp_max(top);
  if (lane == 0) warp_top[warp] = top;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kWarps; ++w) top = fmaxf(top, warp_top[w]);

  double s = 0.0, t = 0.0;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    if (z[i] == -INFINITY) continue;  // Probability 0: 0 * -inf must count as 0, not NaN.
    const float d = (z[i] - top) / temperature;  // Exact division at temperature 1.
    const double e = static_cast<double>(expf(d));
    s += e;
    t = fma(e, static_cast<double>(d), t);
  }
  s = warp_sum(s);
  t = warp_sum(t);
  if (lane == 0) {
    warp_s[warp] = s;
    warp_t[warp] = t;
  }
  __syncthreads();
  if (tid == 0) {
    double* out = stats + (static_cast<std::size_t>(blockIdx.y) * chunks + blockIdx.x) * kNumStats;
    out[kTop] = static_cast<double>(top);
    out[kSum] = warp_s[0] + warp_s[1] + warp_s[2] + warp_s[3];
    out[kWeighted] = warp_t[0] + warp_t[1] + warp_t[2] + warp_t[3];
  }
}

// One block, of one warp, per row.
__global__ void merge_kernel(const double* __restrict__ stats, int chunks, double temperature,
                             float* __restrict__ logsumexp, float* __restrict__ entropy) {
  const int row = blockIdx.x, lane = threadIdx.x;
  const double* in = stats + static_cast<std::size_t>(row) * chunks * kNumStats;

  float top_f = -INFINITY;
  for (int c = lane; c < chunks; c += kLanes) {
    top_f = fmaxf(top_f, static_cast<float>(in[c * kNumStats + kTop]));  // Exact: was FP32.
  }
  const double top = static_cast<double>(warp_max(top_f));

  double s = 0.0, t = 0.0;
  for (int c = lane; c < chunks; c += kLanes) {
    const double* chunk = in + c * kNumStats;
    if (chunk[kSum] == 0.0) continue;  // Every logit of the chunk is -inf.
    // Rescale from the chunk's largest logit to the row's: z - top = (z - m) + shift.
    const double shift = (chunk[kTop] - top) / temperature;
    const double scale = exp(shift);
    s = fma(scale, chunk[kSum], s);
    t = fma(scale, fma(shift, chunk[kSum], chunk[kWeighted]), t);
  }
  s = warp_sum(s);
  t = warp_sum(t);
  if (lane == 0) {
    const double log_s = log(s);
    logsumexp[row] = static_cast<float>(top / temperature + log_s);
    entropy[row] = static_cast<float>(log_s - t / s);
  }
}

}  // namespace

std::size_t softmax_entropy_scratch_size(int vocab, int rows) {
  return static_cast<std::size_t>(rows) * div_ceil(vocab, kChunk) * kNumStats;
}

void softmax_entropy(const float* logits, int vocab, int rows, double* scratch, float* logsumexp,
                     float* entropy, cudaStream_t stream, float temperature) {
  require(vocab > 0 && rows > 0, "softmax_entropy: vocab and rows must be > 0");
  require(temperature > 0.0f && temperature < INFINITY,
          "softmax_entropy: the temperature must be finite and > 0");
  const int chunks = div_ceil(vocab, kChunk);
  chunk_kernel<<<dim3(chunks, rows), kThreads, 0, stream>>>(logits, vocab, chunks, temperature,
                                                            scratch);
  check_launch("softmax_entropy");
  merge_kernel<<<rows, kLanes, 0, stream>>>(scratch, chunks, temperature, logsumexp, entropy);
  check_launch("softmax_entropy merge");
}

}  // namespace nanoinfer::kernels
