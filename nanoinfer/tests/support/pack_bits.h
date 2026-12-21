#pragma once

// Packs signed `bits`-bit integers as compressed-tensors does (docs/SPEC.md §4.6), one bit at a
// time, so that tests do not share the code under test's word arithmetic. CUDA-free.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nanoinfer::test_support {

// `rows` rows of `count` integers each, row-major. Each row is one little-endian bit stream that
// starts on a 32-bit word; an integer q is stored as q + 2^(bits - 1).
inline std::vector<std::uint32_t> pack_rows(const std::vector<int>& q, std::size_t rows,
                                            std::size_t count, int bits) {
  const std::size_t words = (count * bits + 31) / 32;
  std::vector<std::uint32_t> packed(rows * words);
  for (std::size_t i = 0; i < rows * count; ++i) {
    const unsigned stored = static_cast<unsigned>(q[i] + (1 << (bits - 1)));
    for (int b = 0; b < bits; ++b) {
      const std::size_t at = i % count * bits + b;
      packed[i / count * words + at / 32] |= ((stored >> b) & 1u) << (at % 32);
    }
  }
  return packed;
}

// The inverse of pack_rows().
inline std::vector<int> unpack_rows(const std::vector<std::uint32_t>& packed, std::size_t rows,
                                    std::size_t count, int bits) {
  const std::size_t words = (count * bits + 31) / 32;
  std::vector<int> q(rows * count, -(1 << (bits - 1)));
  for (std::size_t i = 0; i < rows * count; ++i) {
    for (int b = 0; b < bits; ++b) {
      const std::size_t at = i % count * bits + b;
      q[i] += static_cast<int>((packed[i / count * words + at / 32] >> (at % 32)) & 1u) << b;
    }
  }
  return q;
}

}  // namespace nanoinfer::test_support
