#pragma once

// Log-sum-exp and entropy (nats) of the softmax over each row of logits, in one pass over them. At
// temperature T, z below stands for logit / T.
//
// Online softmax: the row is cut into chunks of 1024 logits. Each chunk keeps three numbers
// relative to its own largest logit m: m, S = sum of exp(z - m), and T = sum of
// exp(z - m) * (z - m). Chunks merge by rescaling to the largest logit M of the row, and then
//   logsumexp = M + ln(S)   and   entropy = ln(S) - T / S.
//
// Precision: exp(z - m) is FP32; every sum, the rescaling, and the final formulas are FP64. A
// vocabulary has about 150,000 logits, too many for a plain FP32 sum to stay within a few ulps.
//
// Determinism: the order of every sum depends only on `vocab`. Within a chunk, each of 128
// threads adds its 8 logits in order, 32 threads at a time are added with a fixed butterfly, and
// the four results are added in order. Between chunks, lane c % 32 adds chunk c in order, and
// the lanes are added with a fixed butterfly.

#include <cstddef>

#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

// FP64 values of scratch that softmax_entropy() needs.
std::size_t softmax_entropy_scratch_size(int vocab, int rows);

// logits: [rows, vocab]; logsumexp, entropy: [rows]. A logit of -inf is a token of probability 0
// and adds nothing. If every logit is -inf there is no distribution, and the entropy is NaN.
// Throws std::invalid_argument on a bad shape, or unless the temperature is finite and > 0.
void softmax_entropy(const float* logits, int vocab, int rows, double* scratch, float* logsumexp,
                     float* entropy, cudaStream_t stream, float temperature = 1.0f);

}  // namespace nanoinfer::kernels
