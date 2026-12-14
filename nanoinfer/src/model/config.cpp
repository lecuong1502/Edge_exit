#include "nanoinfer/model/config.h"

#include <cmath>
#include <limits>
#include <optional>
#include <string>

namespace nanoinfer::model {

namespace {

using io::JsonValue;

std::int64_t positive_int(const JsonValue& root, std::string_view field) {
  const auto v = root.find(field);
  if (!v) throw ConfigError("config.json lacks required field '" + std::string(field) + "'");
  const std::int64_t n = v->as_int64();
  if (n < 1 || n > std::numeric_limits<std::int32_t>::max()) {
    throw ConfigError("config.json field '" + std::string(field) + "' is " + std::to_string(n) +
                      "; expected an integer from 1 to 2^31-1");
  }
  return n;
}

double positive_double(const JsonValue& root, std::string_view field, double fallback) {
  const auto v = root.find(field);
  const double d = v ? v->as_double() : fallback;
  if (!std::isfinite(d) || d <= 0.0) {
    throw ConfigError("config.json field '" + std::string(field) + "' is " + std::to_string(d) +
                      "; expected a positive number");
  }
  return d;
}

// Refuses a feature flag unless it is absent, null, or false.
void refuse_if_set(const JsonValue& root, std::string_view field, std::string_view why) {
  const auto v = root.find(field);
  if (!v || v->is_null() || (v->is_bool() && !v->as_bool())) return;
  throw ConfigError("config.json sets '" + std::string(field) + "', which NanoInfer does not " +
                    "implement (" + std::string(why) + ")");
}

ModelConfig parse_qwen2(const JsonValue& root) {
  ModelConfig c;
  c.architecture = Architecture::kQwen2;
  c.attention_bias = true;  // Qwen2 always has Q, K, and V biases; no config field controls it.
  c.hidden_size = positive_int(root, "hidden_size");
  c.intermediate_size = positive_int(root, "intermediate_size");
  c.num_layers = positive_int(root, "num_hidden_layers");
  c.num_heads = positive_int(root, "num_attention_heads");
  c.num_kv_heads = positive_int(root, "num_key_value_heads");
  c.vocab_size = positive_int(root, "vocab_size");
  c.max_position_embeddings = positive_int(root, "max_position_embeddings");

  if (root.contains("head_dim")) {
    c.head_dim = positive_int(root, "head_dim");
  } else if (c.hidden_size % c.num_heads != 0) {
    throw ConfigError("config.json: hidden_size " + std::to_string(c.hidden_size) +
                      " is not divisible by num_attention_heads " + std::to_string(c.num_heads));
  } else {
    c.head_dim = c.hidden_size / c.num_heads;
  }
  if (c.num_heads % c.num_kv_heads != 0) {
    throw ConfigError("config.json: num_attention_heads " + std::to_string(c.num_heads) +
                      " is not a multiple of num_key_value_heads " +
                      std::to_string(c.num_kv_heads));
  }

  c.rms_norm_eps = positive_double(root, "rms_norm_eps", 1e-6);
  c.rope_theta = positive_double(root, "rope_theta", 10000.0);
  if (const auto v = root.find("tie_word_embeddings")) c.tie_word_embeddings = v->as_bool();

  if (const auto v = root.find("hidden_act"); v && v->as_string() != "silu") {
    throw ConfigError("config.json field 'hidden_act' is '" + std::string(v->as_string()) +
                      "'; NanoInfer implements only 'silu'");
  }
  refuse_if_set(root, "rope_scaling", "RoPE scaling");
  refuse_if_set(root, "use_sliding_window", "sliding-window attention");
  refuse_if_set(root, "use_mrope", "M-RoPE");
  return c;
}

}  // namespace

ModelConfig parse_model_config(const io::JsonValue& root) {
  try {
    if (!root.is_object()) throw ConfigError("config.json is not a JSON object");
    const auto type = root.find("model_type");
    if (!type) throw ConfigError("config.json lacks required field 'model_type'");
    if (type->as_string() == "qwen2") return parse_qwen2(root);
    throw ConfigError("config.json has model_type '" + std::string(type->as_string()) +
                      "'; NanoInfer supports only 'qwen2' so far (Qwen3 and Llama arrive with "
                      "milestone N3)");
  } catch (const io::JsonError& e) {
    throw ConfigError(std::string("config.json: ") + e.what());
  }
}

ModelConfig load_model_config(const std::filesystem::path& model_dir) {
  const auto path = model_dir / "config.json";
  try {
    const io::JsonDocument doc = io::JsonDocument::read_file(path);
    return parse_model_config(doc.root());
  } catch (const ConfigError& e) {
    // parse_model_config says "config.json"; name the full path instead.
    std::string msg = e.what();
    if (msg.rfind("config.json", 0) == 0) msg.erase(0, std::string_view("config.json").size());
    throw ConfigError(path.string() + msg);
  } catch (const std::runtime_error& e) {  // JsonError from reading the file names it already.
    throw ConfigError(e.what());
  }
}

}  // namespace nanoinfer::model
