#pragma once

// A tiny random Qwen2 model directory (config.json + model.safetensors) for tests.

#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "nanoinfer/kernels/bf16.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/qwen2_weights.h"
#include "support/safetensors_builder.h"

namespace nanoinfer::test_support {

inline model::ModelConfig tiny_qwen2_config(bool tied = false) {
  model::ModelConfig c;
  c.hidden_size = 8;
  c.intermediate_size = 16;
  c.num_layers = 2;
  c.num_heads = 2;
  c.num_kv_heads = 1;
  c.head_dim = 4;
  c.vocab_size = 10;
  c.max_position_embeddings = 64;
  c.rms_norm_eps = 1e-6;
  c.rope_theta = 10000.0;
  c.tie_word_embeddings = tied;
  c.attention_bias = true;
  return c;
}

inline std::string tiny_qwen2_config_json(bool tied = false) {
  return std::string(R"({"model_type": "qwen2", "hidden_size": 8, "intermediate_size": 16,
    "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
    "vocab_size": 10, "max_position_embeddings": 64, "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0, "torch_dtype": "bfloat16", "tie_word_embeddings": )") +
         (tied ? "true" : "false") + "}";
}

// BF16 tensors with distinct bytes for every spec of `config`.
inline std::vector<FakeTensor> tiny_qwen2_tensors(const model::ModelConfig& config) {
  std::vector<FakeTensor> out;
  unsigned seed = 1;
  for (const auto& spec : model::qwen2_tensor_specs(config)) {
    std::size_t n = 1;
    for (auto d : spec.shape) n *= static_cast<std::size_t>(d);
    out.push_back({spec.name, "BF16", spec.shape, pattern_bytes(2 * n, seed++)});
  }
  return out;
}

// Writes config.json and model.safetensors for a tiny Qwen2 model into a fresh directory;
// `edit` may change the tensor list first, to make broken weights.
inline std::filesystem::path write_tiny_qwen2(
    const std::string& name, bool tied = false,
    const std::function<void(std::vector<FakeTensor>&)>& edit = {}) {
  const auto dir = fresh_dir(name);
  auto tensors = tiny_qwen2_tensors(tiny_qwen2_config(tied));
  if (edit) edit(tensors);
  write_file(dir / "config.json", tiny_qwen2_config_json(tied));
  write_file(dir / "model.safetensors", safetensors_bytes(tensors));
  return dir;
}

enum class LmHead { kOwn, kTied, kCopyOfEmbeddings };

// A tiny model the kernels can run (head_dim 32, vocabulary 100), with seeded random weights. The
// LM head comes last, so the other weights do not depend on `lm_head`.
inline std::filesystem::path write_runnable_qwen2(const std::string& name,
                                                  LmHead lm_head = LmHead::kOwn) {
  const auto dir = fresh_dir(name);
  write_file(dir / "config.json", std::string(R"({"model_type": "qwen2", "hidden_size": 64,
    "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 2,
    "num_key_value_heads": 1, "vocab_size": 100, "max_position_embeddings": 512,
    "rms_norm_eps": 1e-06, "rope_theta": 10000.0, "tie_word_embeddings": )") +
                                      std::string(lm_head == LmHead::kTied ? "true" : "false") +
                                      "}");
  std::mt19937 gen(50);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<FakeTensor> tensors;
  for (const auto& spec : model::qwen2_tensor_specs(model::load_model_config(dir))) {
    std::size_t n = 1;
    for (auto d : spec.shape) n *= static_cast<std::size_t>(d);
    std::string data(2 * n, '\0');
    for (std::size_t i = 0; i < n; ++i) {
      const kernels::Bf16 v = kernels::to_bf16(dist(gen));
      std::memcpy(&data[2 * i], &v, 2);
    }
    if (spec.name == "lm_head.weight" && lm_head == LmHead::kCopyOfEmbeddings) {
      data = tensors.front().data;  // The embeddings come first.
    }
    tensors.push_back({spec.name, "BF16", spec.shape, std::move(data)});
  }
  write_file(dir / "model.safetensors", safetensors_bytes(tensors));
  return dir;
}

}  // namespace nanoinfer::test_support
