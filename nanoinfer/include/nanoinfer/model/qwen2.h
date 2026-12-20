#pragma once

// The Qwen2 graph at BF16: tokens of one sequence in, hidden states and logits out.
//
// Keys and values live in a runtime::KvCache, so the same model serves main sequences and their
// side branches. Prefill and decode are the same call with a different number of tokens, and give
// the same bits (docs/SPEC.md §4.4). One call can also take a token of each sequence of a static
// batch, each at its own position, and a row's results never depend on the other rows. Work runs
// on the default stream of the current CUDA device.

#include <cstddef>
#include <cstdint>
#include <span>

#include "nanoinfer/device_array.h"
#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/kv_cache.h"

namespace nanoinfer::model {

class Qwen2 {
 public:
  // Device memory of the buffers a model with this config needs for positions below max_length.
  static std::size_t workspace_bytes(const ModelConfig& config, int max_length);

  // Allocates every intermediate buffer for positions below `max_length`, so that nothing is
  // allocated while running. Throws std::invalid_argument if max_length exceeds the model's
  // maximum positions, and std::runtime_error, naming the sizes, if the device lacks memory.
  Qwen2(Qwen2Weights weights, int max_length);

  // One token of one sequence, at its position.
  struct Token {
    runtime::KvCache::Sequence sequence;
    std::int32_t id = 0;
    int position = 0;
  };

  // Runs 1 to kMaxRows tokens, row r being tokens[r], and writes their keys and values into
  // `cache`. The tokens of one sequence must be one run of consecutive positions, in order, and
  // each run must be a write that KvCache::check_write() accepts (going back to an earlier position
  // restarts from there). Throws std::invalid_argument, running nothing, on a token outside the
  // vocabulary, a position at or past max_length, a cache made for another model, a sequence
  // whose tokens are not one run, or a write the cache refuses.
  void forward(runtime::KvCache& cache, std::span<const Token> tokens);

  // forward() on consecutive tokens of sequence `s`, the first at position `first_position`.
  void forward(runtime::KvCache& cache, runtime::KvCache::Sequence s,
               std::span<const std::int32_t> ids, int first_position);

  // Results of the last forward(), one row per token, valid until the next call. Device pointers.
  const kernels::Bf16* hidden() const { return hidden_.get(); }  // After the final norm.
  // Runs the LM head on `rows` rows from `first_row`: FP32 [rows, vocab]. Prefill needs only the
  // last row, so the LM head is not part of forward().
  const float* logits(int first_row, int rows);

  const ModelConfig& config() const { return weights_.config; }
  int max_length() const { return max_length_; }

 private:
  void attention_block(runtime::KvCache& cache, std::size_t layer, int rows, int max_len);
  void mlp_block(std::size_t layer, int rows);

  Qwen2Weights weights_;
  int max_length_ = 0;
  int rows_ = 0;  // Of the last forward().

  DeviceArray<float> inv_freq_;
  DeviceArray<std::int32_t> ids_, positions_;   // [kMaxRows]
  DeviceArray<kernels::KvSequence> sequences_;  // [kMaxRows]: where each row's sequence is.

  // Per row: the hidden state, its normalized copy, queries, keys, values, the attention output,
  // and a sublayer's output.
  DeviceArray<kernels::Bf16> hidden_, normed_, q_, k_, v_, attn_, out_, mlp_scratch_;
  DeviceArray<float> attention_scratch_, logits_;
};

}  // namespace nanoinfer::model
