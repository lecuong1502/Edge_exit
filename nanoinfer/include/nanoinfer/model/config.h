#pragma once

// Model shapes from a Hugging Face config.json (docs/SPEC.md §4.1, §4.6). The engine never
// hard-codes a shape: everything a graph or kernel needs comes from here.
//
// The Qwen2 architecture (R1-Distill-Qwen-1.5B and OpenReasoning-Nemotron-1.5B) and Qwen3
// (Qwen3-1.7B) are accepted; Llama comes later (milestone N3). Features the engine does not
// implement are refused rather than ignored: RoPE scaling, sliding-window attention, M-RoPE, any
// activation other than SiLU, a bias in Qwen3's attention, and any quantization other than the W4,
// W3, and FP8 that `python -m edgeexit.quant build` writes (docs/SPEC.md §4.2).

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "nanoinfer/io/json.h"

namespace nanoinfer::model {

class ConfigError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class Architecture {
  kQwen2,  // Q, K, and V have a bias.
  kQwen3,  // No bias, but QK-norm: RMSNorm over each head's queries and keys, before RoPE.
};

// How the weights of the decoder's linear layers are stored. The embeddings and the LM head are
// always BF16. The integer formats have groups of 128 inputs with a BF16 scale each, and FP8 has a
// BF16 scale per output.
enum class WeightFormat {
  kBf16,
  kW4,            // INT4, symmetric, as W4-GPTQ is.
  kW4ZeroPoints,  // INT4 with an integer zero point per group, as W4-AWQ is.
  kW3,            // INT3, symmetric.
  kFp8,           // FP8 E4M3. The layers also quantize their inputs to FP8 (kernels/fp8.h).
};

struct ModelConfig {
  Architecture architecture = Architecture::kQwen2;
  std::int64_t hidden_size = 0;
  std::int64_t intermediate_size = 0;
  std::int64_t num_layers = 0;
  std::int64_t num_heads = 0;
  std::int64_t num_kv_heads = 0;
  std::int64_t head_dim = 0;  // config "head_dim"; Qwen2 may omit it: hidden_size / num_heads.
  std::int64_t vocab_size = 0;
  std::int64_t max_position_embeddings = 0;
  double rms_norm_eps = 0.0;
  double rope_theta = 0.0;
  bool tie_word_embeddings = false;
  bool attention_bias = false;  // Q, K, and V projections have a bias (Qwen2).
  bool qk_norm = false;         // Queries and keys are normalized per head (Qwen3).
  WeightFormat weight_format = WeightFormat::kBf16;  // From "quantization_config".

  std::int64_t q_dim() const { return num_heads * head_dim; }
  std::int64_t kv_dim() const { return num_kv_heads * head_dim; }
};

// Parses a config.json root object. Throws ConfigError naming the field and the reason.
//
// Shape fields are required, even those transformers could default, so a truncated config
// cannot load as a different model. Other fields take the defaults of transformers' Qwen2Config
// and Qwen3Config, which are the same, when absent: rms_norm_eps 1e-6, rope_theta 10000,
// tie_word_embeddings false, hidden_act "silu". Without a quantization_config, the weights are
// BF16.
ModelConfig parse_model_config(const io::JsonValue& root);

// Reads <model_dir>/config.json. Errors name the file.
ModelConfig load_model_config(const std::filesystem::path& model_dir);

}  // namespace nanoinfer::model
