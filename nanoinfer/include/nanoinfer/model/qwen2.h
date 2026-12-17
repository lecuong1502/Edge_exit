#pragma once

// The Qwen2 graph at BF16 for one sequence: tokens in, hidden states and logits out.
//
// Prefill and decode are the same call with a different number of tokens, and give the same bits
// (docs/SPEC.md §4.4). Work runs on the default stream of the current CUDA device.

#include <cstddef>
#include <cstdint>
#include <span>

#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/device_array.h"

namespace nanoinfer::model {

class Qwen2 {
 public:
  // Allocates a KV cache for `capacity` tokens and every intermediate buffer, so that nothing is
  // allocated while running. Throws std::invalid_argument if capacity exceeds the model's maximum
  // positions, and std::runtime_error, naming the sizes, if the device lacks memory.
  Qwen2(Qwen2Weights weights, int capacity);

  // Device memory a model with this config and capacity needs on top of its weights.
  static std::size_t workspace_bytes(const ModelConfig& config, int capacity);

  // Runs 1 to kMaxRows consecutive tokens, the first at position `first_position`, and writes
  // their keys and values into the cache. Every earlier position must have been run already.
  // Running a position again overwrites it, so going back to an earlier position restarts from
  // there. Throws std::invalid_argument on a token outside the vocabulary or a position past the
  // capacity.
  void forward(std::span<const std::int32_t> ids, int first_position);

  // Results of the last forward(), one row per token, valid until the next call. Device pointers.
  const kernels::Bf16* hidden() const { return hidden_.get(); }  // After the final norm.
  // Runs the LM head on `rows` rows from `first_row`: FP32 [rows, vocab]. Prefill needs only the
  // last row, so the LM head is not part of forward().
  const float* logits(int first_row, int rows);

  const ModelConfig& config() const { return weights_.config; }
  int capacity() const { return capacity_; }

 private:
  void attention_block(std::size_t layer, int rows, int max_len);
  void mlp_block(std::size_t layer, int rows);

  Qwen2Weights weights_;
  int capacity_ = 0;
  int rows_ = 0;  // Of the last forward().

  runtime::DeviceArray<kernels::Bf16> kv_;  // [layers, {K, V}, capacity, kv_heads, head_dim]
  runtime::DeviceArray<float> inv_freq_;
  runtime::DeviceArray<std::int32_t> ids_, positions_, slots_;  // [kMaxRows]; every slot is 0.

  // Per row: the hidden state, its normalized copy, queries, keys, values, the attention output,
  // and a sublayer's output.
  runtime::DeviceArray<kernels::Bf16> hidden_, normed_, q_, k_, v_, attn_, out_, mlp_scratch_;
  runtime::DeviceArray<float> attention_scratch_, logits_;
};

}  // namespace nanoinfer::model
