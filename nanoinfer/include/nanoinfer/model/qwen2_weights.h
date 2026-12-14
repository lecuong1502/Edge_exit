#pragma once

// The tensors a Qwen2 model needs, derived from its config (docs/SPEC.md §4.6), and a check
// that a set of weight files holds exactly those. CUDA-free.
//
// Names follow transformers' Qwen2ForCausalLM. Linear weights keep the transformers layout
// [out_features, in_features], row-major, so each output is one contiguous row: the layout a
// GEMV reads.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/io/safetensors.h"
#include "nanoinfer/model/config.h"

namespace nanoinfer::model {

class WeightsError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct TensorSpec {
  std::string name;
  std::vector<std::int64_t> shape;
};

// Every tensor, in upload order: embeddings, then each layer, then the final norm and, unless
// the embeddings are tied, the LM head. Per layer: input_layernorm, q/k/v projections with
// biases, o_proj, post_attention_layernorm, gate/up/down projections.
std::vector<TensorSpec> qwen2_tensor_specs(const ModelConfig& config);

// Throws WeightsError reporting every missing tensor, unexpected tensor, wrong shape, and wrong
// dtype: the count of all of them, and the first 20 in full. A tied model must not carry
// lm_head.weight: it would be ignored, so its presence suggests the config and the weights
// disagree.
void check_qwen2_weights(const ModelConfig& config, const io::WeightSet& weights,
                         io::DType dtype = io::DType::kBF16);

}  // namespace nanoinfer::model
