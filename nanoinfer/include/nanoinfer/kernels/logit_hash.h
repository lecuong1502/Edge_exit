#pragma once

// A 64-bit hash of each row of FP32 logits, to compare logits bit for bit without copying them
// (T3, T4 in docs/SPEC.md §9). Not on the decode path: only runs that ask for hashes call it.
//
// hash = mix64(vocab + sum over i of mix64((i << 32) | bits(logits[i]))) mod 2^64, where mix64 is
// SplitMix64's finalizer. For a fixed i, the term is a bijection of the bits, so changing any one
// logit's bits (-0 against +0 included) always changes the hash. The sum is exact and
// associative, so the result does not depend on how the kernel splits it.

#include <cstdint>
#include <span>

#include "nanoinfer/kernels/bf16.h"
#include "nanoinfer/kernels/kernel.h"

namespace nanoinfer::kernels {

NANOINFER_HOST_DEVICE constexpr std::uint64_t mix64(std::uint64_t x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 31;
  return x;
}

NANOINFER_HOST_DEVICE constexpr std::uint64_t logit_hash_term(std::uint32_t index,
                                                              std::uint32_t bits) {
  return mix64((std::uint64_t{index} << 32) | bits);
}

NANOINFER_HOST_DEVICE constexpr std::uint64_t logit_hash_finish(std::uint64_t sum, int vocab) {
  return mix64(sum + static_cast<std::uint64_t>(vocab));
}

// The reference: the hash of one row, on the host.
std::uint64_t logit_hash(std::span<const float> row);

// logits: [rows, vocab] on the device; hashes: [rows] on the device. Throws
// std::invalid_argument if vocab or rows < 1.
void logit_hash(const float* logits, int vocab, int rows, std::uint64_t* hashes,
                cudaStream_t stream);

}  // namespace nanoinfer::kernels
