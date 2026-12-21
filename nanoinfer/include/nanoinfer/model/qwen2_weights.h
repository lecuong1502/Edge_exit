#pragma once

// The tensors a Qwen2 model needs, derived from its config (docs/SPEC.md §4.6), and a check
// that a set of weight files holds exactly those. CUDA-free.
//
// Names follow transformers' Qwen2ForCausalLM. Linear weights keep the transformers layout
// [out_features, in_features], row-major, so each output is one contiguous row: the layout a
// GEMV reads.
//
// A W4 or W3 model (ModelConfig::weight_format) is in the compressed-tensors layout. In place of
// each decoder linear layer's `weight` its files hold `weight_packed`, `weight_scale`,
// `weight_shape`, and with zero points `weight_zero_point`. The device holds `weight_packed` as it
// is. For W3 it also holds `weight_scale` as it is (nanoinfer/kernels/w3_layout.h); for W4 it joins
// the scales and zero points into `weight_groups` (w4_layout.h, and w4_groups() here).
//
// An FP8 model has FP8 E4M3 `weight`s and a `weight_scale` per output, and the device holds both as
// they are.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/io/safetensors.h"
#include "nanoinfer/kernels/fp8.h"
#include "nanoinfer/kernels/w4_layout.h"
#include "nanoinfer/model/config.h"

namespace nanoinfer::model {

class WeightsError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct TensorSpec {
  std::string name;
  std::vector<std::int64_t> shape;
  io::DType dtype = io::DType::kBF16;
};

// Every tensor of the weight files: embeddings, then each layer, then the final norm and, unless
// the embeddings are tied, the LM head. Per layer: input_layernorm, q/k/v projections with
// biases, o_proj, post_attention_layernorm, gate/up/down projections. Throws WeightsError if a
// linear layer's input size is not a multiple of 128 (W4, W3) or 16 (FP8).
std::vector<TensorSpec> qwen2_tensor_specs(const ModelConfig& config);

// Every tensor of the device layout, in upload order: the same as in the files for a BF16 model.
std::vector<TensorSpec> qwen2_device_specs(const ModelConfig& config);

// Throws WeightsError if an FP8 weight has a NaN, which the GEMV would misread (kernels/fp8.h).
void check_fp8_weight(const io::TensorView& weight, const std::string& name);

// What follows a W4 layer's name in the name of its scales and zero points on the device.
inline constexpr std::string_view kW4GroupsSuffix = ".weight_groups";

// The `weight_groups` of the W4 layer `layer` (such as "model.layers.0.mlp.up_proj"), from its
// scales and, if it has them, its zero points. The files must have passed check_qwen2_weights().
std::vector<kernels::W4Group> w4_groups(const io::WeightSet& files, const std::string& layer);

// Throws WeightsError reporting every missing tensor, unexpected tensor, wrong shape, and wrong
// dtype, and every `weight_shape` that is not its packed weights' shape: the count of all of them,
// and the first 20 in full. A tied model must not carry
// lm_head.weight: it would be ignored, so its presence suggests the config and the weights
// disagree.
void check_qwen2_weights(const ModelConfig& config, const io::WeightSet& weights);

}  // namespace nanoinfer::model
