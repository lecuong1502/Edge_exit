#pragma once

// Philox-4x32-10 and the sampler's key layout (docs/SPEC.md §4.3, ADR-0003, ADR-0009), the same on
// the host and on the device. CUDA-free.
//
// A draw depends only on (seed, query_id, branch_id, position), never on the batch or on the order
// of execution. The key is the seed, low word first. The counter is (query_id, position,
// branch_id low word, branch_id high word), where position is the absolute position of the token
// being drawn. edgeexit/oracle/sampling.py is the reference.

#include <cstdint>
#include <stdexcept>
#include <string>

#include "nanoinfer/kernels/bf16.h"  // NANOINFER_HOST_DEVICE

namespace nanoinfer::kernels {

struct Philox4 {
  std::uint32_t v[4];
};

// Ten rounds of Philox-4x32 on `counter` with the key (k0, k1).
NANOINFER_HOST_DEVICE inline Philox4 philox4x32_10(Philox4 counter, std::uint32_t k0,
                                                   std::uint32_t k1) {
  constexpr std::uint32_t kM0 = 0xD2511F53u, kM1 = 0xCD9E8D57u;  // Multipliers.
  constexpr std::uint32_t kW0 = 0x9E3779B9u, kW1 = 0xBB67AE85u;  // Key increments.
  std::uint32_t* c = counter.v;
  for (int round = 0; round < 10; ++round) {
    if (round > 0) {
      k0 += kW0;
      k1 += kW1;
    }
    const std::uint64_t p0 = std::uint64_t{kM0} * c[0], p1 = std::uint64_t{kM1} * c[2];
    const Philox4 next{
        {static_cast<std::uint32_t>(p1 >> 32) ^ c[1] ^ k0, static_cast<std::uint32_t>(p1),
         static_cast<std::uint32_t>(p0 >> 32) ^ c[3] ^ k1, static_cast<std::uint32_t>(p0)}};
    counter = next;
  }
  return counter;
}

// What identifies one draw. The main sequence has branch_id 0; see side_branch_id().
struct SamplerKey {
  std::uint64_t seed = 0;
  std::uint32_t query_id = 0;
  std::uint32_t position = 0;  // Of the token being drawn.
  std::uint64_t branch_id = 0;
};

NANOINFER_HOST_DEVICE inline Philox4 philox_words(const SamplerKey& k) {
  return philox4x32_10({{k.query_id, k.position, static_cast<std::uint32_t>(k.branch_id),
                         static_cast<std::uint32_t>(k.branch_id >> 32)}},
                       static_cast<std::uint32_t>(k.seed),
                       static_cast<std::uint32_t>(k.seed >> 32));
}

// The draw in [0, 1): the top 24 bits of the first word, so it is exact in FP32.
NANOINFER_HOST_DEVICE inline float sampler_uniform(const SamplerKey& k) {
  return static_cast<float>(philox_words(k).v[0] >> 8) * (1.0f / 16777216.0f);
}

// `1<<63 | kind<<56 | variant<<48 | replica<<32 | fork_pos` (SPEC §4.3). kind is the run spec's
// branch_kind_codes value; variant the index in probe_prompts or exit_suffixes; replica counts
// repeated samples on one fork; fork_pos is the position of the last prefix token. Host only:
// throws std::invalid_argument if a field does not fit.
inline std::uint64_t side_branch_id(std::uint32_t kind, std::uint32_t variant,
                                    std::uint32_t replica, std::uint32_t fork_pos) {
  if (kind >= (1u << 7) || variant >= (1u << 8) || replica >= (1u << 16)) {
    throw std::invalid_argument("side_branch_id: kind " + std::to_string(kind) + ", variant " +
                                std::to_string(variant) + ", or replica " +
                                std::to_string(replica) + " does not fit in 7, 8, or 16 bits");
  }
  return std::uint64_t{1} << 63 | std::uint64_t{kind} << 56 | std::uint64_t{variant} << 48 |
         std::uint64_t{replica} << 32 | fork_pos;
}

}  // namespace nanoinfer::kernels
