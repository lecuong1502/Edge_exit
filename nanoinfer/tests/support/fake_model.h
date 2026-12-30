#pragma once

// A tiny random Qwen2 model directory (config.json + model.safetensors) for tests.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "nanoinfer/io/sha256.h"
#include "nanoinfer/kernels/bf16.h"
#include "nanoinfer/kernels/fp8.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/weight_specs.h"
#include "support/pack_bits.h"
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
  for (const auto& spec : model::file_tensor_specs(config)) {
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
// LM head comes last, so the other weights do not depend on `lm_head`; and a model of fewer layers
// has the embeddings and first layers of one with more.
inline std::filesystem::path write_runnable_qwen2(const std::string& name,
                                                  LmHead lm_head = LmHead::kOwn, int layers = 2) {
  const auto dir = fresh_dir(name);
  write_file(dir / "config.json", std::string(R"({"model_type": "qwen2", "hidden_size": 64,
    "intermediate_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1,
    "num_hidden_layers": )") + std::to_string(layers) +
                                      R"(, "vocab_size": 100, "max_position_embeddings": 512,
    "rms_norm_eps": 1e-06, "rope_theta": 10000.0, "tie_word_embeddings": )" +
                                      std::string(lm_head == LmHead::kTied ? "true" : "false") +
                                      "}");
  std::mt19937 gen(50);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<FakeTensor> tensors;
  for (const auto& spec : model::file_tensor_specs(model::load_model_config(dir))) {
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

// A small model the kernels can run, at a quantized precision, and the same model in BF16. Every
// scale is a power of two, so BF16 holds every dequantized weight exactly: the two compute the
// same function, up to the order of their sums.
struct QuantizedPair {
  std::filesystem::path quantized;  // With a manifest.json, as `python -m edgeexit.quant build`.
  std::filesystem::path bf16;
};

inline int precision_bits(const std::string& precision) {
  return precision == "fp8" ? 8 : precision == "w3" ? 3 : 4;
}

// config.json of the pair, whose layers have 128 or 256 inputs; `precision` may be "bf16".
inline std::string pair_config(const std::string& precision) {
  std::string s = R"({"model_type": "qwen2", "hidden_size": 128, "intermediate_size": 256,
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
    "vocab_size": 100, "max_position_embeddings": 512, "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0, "tie_word_embeddings": false)";
  if (precision == "fp8") {
    s += R"(, "quantization_config": {"quant_method": "compressed-tensors",
      "quantization_status": "compressed", "format": "float-quantized", "ignore": ["lm_head"],
      "config_groups": {"group_0": {"targets": ["Linear"],
      "input_activations": {"num_bits": 8, "type": "float", "strategy": "token", "dynamic": true,
                            "symmetric": true},
      "output_activations": null,
      "weights": {"num_bits": 8, "type": "float", "strategy": "channel", "dynamic": false,
                  "symmetric": true}}}})";
  } else if (precision != "bf16") {
    s += R"(, "quantization_config": {"quant_method": "compressed-tensors",
      "quantization_status": "compressed", "format": "pack-quantized", "ignore": ["lm_head"],
      "config_groups": {"group_0": {"targets": ["Linear"], "input_activations": null,
      "output_activations": null, "weights": {"num_bits": )" +
         std::to_string(precision_bits(precision)) + R"(, "type": "int", "strategy": "group",
      "group_size": 128, "dynamic": false, "symmetric": )" +
         (precision == "w4-awq" ? "false" : "true") + "}}}}";
  }
  return s + "}";
}

// `precision` is "w4-awq", "w4-gptq", "w3", or "fp8". An FP8 model also quantizes its layers'
// inputs, so it does not compute what the BF16 one does. `edit` may change the quantized model's
// tensors.
inline QuantizedPair write_quantized_pair(
    const std::string& name, const std::string& precision,
    const std::function<void(std::vector<FakeTensor>&)>& edit = nullptr) {
  constexpr int kGroupSize = 128;
  const int bits = precision_bits(precision);
  const bool zero_points = precision == "w4-awq";
  const QuantizedPair dirs{fresh_dir(name + "_quantized"), fresh_dir(name + "_bf16")};
  write_file(dirs.quantized / "config.json", pair_config(precision));
  write_file(dirs.bf16 / "config.json", pair_config("bf16"));

  std::mt19937 gen(60);
  std::normal_distribution<float> normal(0.0f, 0.5f);
  std::uniform_int_distribution<int> integer(-(1 << (bits - 1)), (1 << (bits - 1)) - 1);
  std::uniform_int_distribution<int> shift(4, 6);
  auto bytes_of = [](const auto& v) {
    return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]));
  };
  std::vector<FakeTensor> quantized, bf16;
  for (const auto& spec : model::file_tensor_specs(model::load_model_config(dirs.bf16))) {
    if (spec.name.find("_proj.weight") == std::string::npos) {
      std::int64_t n = 1;
      for (auto d : spec.shape) n *= d;
      std::vector<kernels::Bf16> v;
      for (std::int64_t i = 0; i < n; ++i) v.push_back(kernels::to_bf16(normal(gen)));
      quantized.push_back({spec.name, "BF16", spec.shape, bytes_of(v)});
      bf16.push_back(quantized.back());
      continue;
    }
    if (precision == "fp8") {
      std::uniform_int_distribution<int> magnitude(0, 0x3F), sign(0, 1);  // Below 2.
      std::vector<kernels::Fp8> weight;
      std::vector<kernels::Bf16> scale, dense;
      for (std::int64_t o = 0; o < spec.shape[0]; ++o) {
        scale.push_back(kernels::to_bf16(std::ldexp(1.0f, 3 - shift(gen))));
        for (std::int64_t i = 0; i < spec.shape[1]; ++i) {
          weight.push_back({static_cast<std::uint8_t>(sign(gen) << 7 | magnitude(gen))});
          dense.push_back(
              kernels::to_bf16(kernels::to_float(weight.back()) * kernels::to_float(scale.back())));
        }
      }
      quantized.push_back({spec.name, "F8_E4M3", spec.shape, bytes_of(weight)});
      quantized.push_back({spec.name + "_scale", "BF16", {spec.shape[0], 1}, bytes_of(scale)});
      bf16.push_back({spec.name, "BF16", spec.shape, bytes_of(dense)});
      continue;
    }
    const std::int64_t out = spec.shape[0], in = spec.shape[1], groups = in / kGroupSize;
    std::vector<kernels::Bf16> scale, dense;
    std::vector<int> q, zero, zero_columns(out * groups);
    for (std::int64_t i = 0; i < out * groups; ++i) {
      scale.push_back(kernels::to_bf16(std::ldexp(1.0f, -shift(gen))));
      zero.push_back(zero_points ? integer(gen) : 0);
      zero_columns[i % groups * out + i / groups] = zero.back();
    }
    for (std::int64_t i = 0; i < out * in; ++i) {
      q.push_back(integer(gen));
      const std::int64_t g = i / in * groups + i % in / kGroupSize;
      dense.push_back(
          kernels::to_bf16(static_cast<float>(q.back() - zero[g]) * kernels::to_float(scale[g])));
    }
    const std::vector<std::int64_t> shape = {out, in};
    quantized.push_back({spec.name + "_packed",
                         "I32",
                         {out, in * bits / 32},
                         bytes_of(pack_rows(q, out, in, bits))});
    quantized.push_back({spec.name + "_scale", "BF16", {out, groups}, bytes_of(scale)});
    quantized.push_back({spec.name + "_shape", "I64", {2}, bytes_of(shape)});
    if (zero_points) {  // Packed down each column of [out, groups].
      const auto columns = pack_rows(zero_columns, groups, out, bits);
      const std::int64_t words = static_cast<std::int64_t>(columns.size()) / groups;
      std::vector<std::uint32_t> rows(columns.size());
      for (std::int64_t i = 0; i < words * groups; ++i) {
        rows[i % words * groups + i / words] = columns[i];
      }
      quantized.push_back({spec.name + "_zero_point", "I32", {words, groups}, bytes_of(rows)});
    }
    bf16.push_back({spec.name, "BF16", spec.shape, bytes_of(dense)});
  }
  if (edit) edit(quantized);
  write_file(dirs.quantized / "model.safetensors", safetensors_bytes(quantized));
  write_file(dirs.bf16 / "model.safetensors", safetensors_bytes(bf16));
  const std::string config = io::sha256_file_hex(dirs.quantized / "config.json");
  const std::string weights = io::sha256_file_hex(dirs.quantized / "model.safetensors");
  write_file(dirs.quantized / "manifest.json",
             R"({"schema_version": 1, "kind": "quantized_model", "model_id": "test/tiny",
      "model_revision": "abc123", "precision": ")" +
                 precision +
                 R"(", "lm_head_dtype": "bf16", "checkpoint_sha256": {"model.safetensors": ")" +
                 weights + R"("}, "files": {"config.json": ")" + config +
                 R"(", "model.safetensors": ")" + weights + "\"}}\n");
  return dirs;
}

}  // namespace nanoinfer::test_support
