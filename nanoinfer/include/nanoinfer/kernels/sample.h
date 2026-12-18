#pragma once

// Draws one token per row of logits (docs/SPEC.md §4.3): temperature, then top-k, then top-p, as
// Hugging Face's warpers apply them, then the inverse CDF of a Philox draw (philox.h) over the
// kept tokens in token-ID order. Temperature 0 is greedy, with argmax()'s tie rule.
//
// The kept set: with z' = z / temperature, top-k keeps the tokens whose z' is at least the k-th
// largest; top-p then keeps the fewest most likely of those whose probability, renormalized over
// them, adds up to at least top_p. Tokens tied at either threshold are all kept (HF sorts, and
// keeps an arbitrary subset of a tie). Each threshold is found by a binary search on the order of
// z' values, with no sort.
//
// Precision: z' and the weights exp(z' - max z') are FP32. The masses that set the top-p
// threshold are FP32 sums; the CDF is an FP64 sum, so the draw lands on the token that FP64 would
// choose unless it is within about 1e-7 of a boundary.
//
// Determinism: one block per row, so a row's token depends only on its logits, settings, and key,
// never on the other rows. Every sum adds each of 1024 threads' contiguous ranges of the row in
// order, then the threads with a fixed tree (masses) or in thread order (the CDF).

#include <cstddef>
#include <cstdint>

#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/kernels/philox.h"

namespace nanoinfer::kernels {

struct SamplingParams {
  float temperature = 0.0f;  // 0 means greedy.
  float top_p = 1.0f;        // In (0, 1]; 1 means off.
  std::int32_t top_k = 0;    // 0 means off.
};

struct SampleOutputs {
  std::int32_t* ids = nullptr;  // [rows]: the token, or -1 if the row has a NaN or no finite logit.
  float* logprobs = nullptr;    // [rows] or null: logits[id] - logsumexp[row], the token's log
                                // probability under the model's own distribution.
  std::int32_t* kept = nullptr;  // [rows] or null: how many tokens were left to draw from.
};

// FP32 values of scratch that sample() needs.
std::size_t sample_scratch_size(int vocab, int rows);

// logits: [rows, vocab]; params, keys: [rows], on the device. logsumexp: [rows] from
// softmax_entropy(), needed only for logprobs. Throws std::invalid_argument on a bad shape.
void sample(const float* logits, int vocab, int rows, const SamplingParams* params,
            const SamplerKey* keys, const float* logsumexp, float* scratch,
            const SampleOutputs& out, cudaStream_t stream);

}  // namespace nanoinfer::kernels
