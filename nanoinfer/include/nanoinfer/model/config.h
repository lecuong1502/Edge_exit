#pragma once

// Model shapes from a Hugging Face config.json (docs/SPEC.md §4.1, §4.6). The engine never
// hard-codes a shape: everything a graph or kernel needs comes from here.
//
// Only the Qwen2 architecture is accepted for now (R1-Distill-Qwen-1.5B and
// OpenReasoning-Nemotron-1.5B). Qwen3 and Llama come with their graphs (milestone N3). Features
// the engine does not implement are refused rather than ignored: RoPE scaling, sliding-window
// attention, M-RoPE, any activation other than SiLU, and any quantization other than the W4 that
// `python -m edgeexit.quant build` writes (docs/SPEC.md §4.2).

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

#include "nanoinfer/io/json.h"

namespace nanoinfer::model {

class ConfigError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class Architecture { kQwen2 };

// W4 weights in the decoder's linear layers: INT4 in groups of 128 inputs, a BF16 scale each. The
// embeddings and the LM head stay BF16.
struct W4Format {
  bool zero_points = false;  // An integer zero point per group too (asymmetric, as AWQ's are).
};

struct ModelConfig {
  Architecture architecture = Architecture::kQwen2;
  std::int64_t hidden_size = 0;
  std::int64_t intermediate_size = 0;
  std::int64_t num_layers = 0;
  std::int64_t num_heads = 0;
  std::int64_t num_kv_heads = 0;
  std::int64_t head_dim = 0;  // config "head_dim" if present, else hidden_size / num_heads.
  std::int64_t vocab_size = 0;
  std::int64_t max_position_embeddings = 0;
  double rms_norm_eps = 0.0;
  double rope_theta = 0.0;
  bool tie_word_embeddings = false;
  bool attention_bias = false;  // Q, K, and V projections have a bias (always true for Qwen2).
  std::optional<W4Format> w4;   // From "quantization_config"; nullopt: every weight is BF16.

  std::int64_t q_dim() const { return num_heads * head_dim; }
  std::int64_t kv_dim() const { return num_kv_heads * head_dim; }
};

// Parses a config.json root object. Throws ConfigError naming the field and the reason.
//
// Shape fields are required, even those Qwen2Config could default, so a truncated config
// cannot load as a different model. Other fields take transformers' Qwen2Config defaults
// when absent: rms_norm_eps 1e-6, rope_theta 10000, tie_word_embeddings false,
// hidden_act "silu". Without a quantization_config, the weights are BF16.
ModelConfig parse_model_config(const io::JsonValue& root);

// Reads <model_dir>/config.json. Errors name the file.
ModelConfig load_model_config(const std::filesystem::path& model_dir);

}  // namespace nanoinfer::model
