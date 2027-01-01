#pragma once

// Side branches of a stored or running trace (docs/SPEC.md §4.3, ADR-0009, ADR-0010): each forks
// from a prefix of the main sequence, inserts a string of the run spec, and decodes with the
// settings of its kind.

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "nanoinfer/io/run_spec.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/runtime/decode.h"
#include "nanoinfer/runtime/kv_cache.h"

namespace nanoinfer::runtime {

// The strings a branch of this kind may insert, by variant: the run spec's exit_suffixes for exit
// and label answers, and its probe_prompts for the others.
const std::vector<std::vector<std::int32_t>>& inserted_strings(const io::RunSpec& spec,
                                                               io::BranchKind kind);

// The most tokens a branch holds after its prefix, which sizes the KV cache's branches. Throws
// std::invalid_argument if there is no such variant.
std::int64_t branch_tokens(const io::RunSpec& spec, io::BranchKind kind, std::uint32_t variant);

// Throws std::runtime_error if branches of this kind are sampled and the trace has no seed.
void require_branch_seed(const io::RunSpec& spec, io::BranchKind kind,
                         std::optional<std::uint64_t> seed);

// The main sequence that branches fork from, as KvCache holds it: the prompt, then output tokens.
struct MainSequence {
  KvCache::Sequence sequence;
  std::int64_t prompt_tokens = 0;
  std::uint32_t query_id = 0;
  std::optional<std::uint64_t> seed;
};

struct Fork {
  std::int64_t position = 0;  // The output tokens kept: the branch starts after the first ones.
  std::uint32_t variant = 0;  // Of the inserted string.
};

// Decodes one side branch per fork, `batch` at a time, each until EOS, `stop`, or the token limit
// of its kind, and returns their tokens in order. The batch changes no bit (T3). The cache needs
// `batch` free branches of branch_tokens(). Throws std::invalid_argument if a fork or the batch
// does not fit the cache or the model, and as require_branch_seed().
std::vector<Generation> decode_side_branches(model::CausalLm& model, KvCache& cache,
                                             const MainSequence& main, const io::RunSpec& spec,
                                             io::BranchKind kind, std::span<const Fork> forks,
                                             int batch, const StopCondition& stop = {});

// Inserts one string of `strings` per fork, its variant, and decodes nothing: the entropy, in nats,
// of the model's distribution at `temperature` for the token after it, in order. The forks run one
// after another, so the cache needs one free branch. Throws std::invalid_argument if a fork does
// not fit the cache or the model, or there is no such variant, and std::runtime_error if logits
// contain a NaN or +inf, or no finite value.
std::vector<float> side_branch_entropies(model::CausalLm& model, KvCache& cache,
                                         const MainSequence& main,
                                         std::span<const std::vector<std::int32_t>> strings,
                                         std::span<const Fork> forks, float temperature);

}  // namespace nanoinfer::runtime
