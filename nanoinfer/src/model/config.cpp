#include "nanoinfer/model/config.h"

#include <cmath>
#include <limits>
#include <optional>
#include <string>

#include "nanoinfer/kernels/int_layout.h"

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

// The W4, W3, or FP8 format of a compressed-tensors quantization_config. Every field that changes
// how the weights are stored or what a layer computes must have the value `python -m edgeexit.quant
// build` writes; the rest (the observer, for example) only says how the weights were chosen.
WeightFormat parse_weight_format(const JsonValue& q) {
  auto refuse = [&](const std::string& why) {
    throw ConfigError("config.json: " + q.path() + " is not a format NanoInfer implements: " + why);
  };
  auto null_or_empty = [](const std::optional<JsonValue>& v) {
    return !v || v->is_null() || (v->is_object() && v->size() == 0);
  };
  auto is_only = [](const JsonValue& array, std::string_view name) {
    return array.size() == 1 && array[0].as_string() == name;
  };
  if (const auto m = q.at("quant_method").as_string(); m != "compressed-tensors") {
    refuse("quant_method is '" + std::string(m) + "', expected 'compressed-tensors'");
  }
  if (const auto s = q.at("quantization_status").as_string(); s != "compressed") {
    refuse("quantization_status is '" + std::string(s) + "', expected 'compressed'");
  }
  if (const auto f = q.at("format").as_string(); f != "pack-quantized" && f != "float-quantized") {
    refuse("format is '" + std::string(f) +
           "', expected 'pack-quantized' (W4, W3) or 'float-quantized' (FP8)");
  }
  const bool fp8 = q.at("format").as_string() == "float-quantized";
  if (!is_only(q.at("ignore"), "lm_head")) refuse("it must leave only lm_head unquantized");
  for (const char* field : {"kv_cache_scheme", "transform_config", "sparsity_config"}) {
    if (!null_or_empty(q.find(field))) refuse(std::string("it sets ") + field);
  }
  const auto groups = q.at("config_groups").members();
  if (groups.size() != 1) refuse("it has " + std::to_string(groups.size()) + " config_groups");
  const JsonValue& group = groups[0].second;
  if (!is_only(group.at("targets"), "Linear")) refuse("its targets must be Linear alone");
  if (!null_or_empty(group.find("output_activations"))) refuse("it quantizes output_activations");
  const JsonValue w = group.at("weights");
  if (fp8) {
    // Both are symmetric 8-bit floats: weights with a scale per output, inputs with one per token.
    const JsonValue x = group.at("input_activations");
    auto is_fp8 = [](const JsonValue& v, std::string_view strategy, bool dynamic) {
      return v.at("type").as_string() == "float" && v.at("num_bits").as_int64() == 8 &&
             v.at("strategy").as_string() == strategy && v.at("dynamic").as_bool() == dynamic &&
             v.at("symmetric").as_bool();
    };
    if (!is_fp8(w, "channel", false)) refuse("its FP8 weights must have a scale per channel");
    if (!is_fp8(x, "token", true)) {
      refuse("its input_activations must be FP8 with a dynamic scale per token");
    }
    // It would change how the scale is rounded. The weights' own scales are in the files.
    if (const auto t = x.find("scale_dtype"); t && !t->is_null()) {
      refuse("its input_activations set scale_dtype");
    }
    return WeightFormat::kFp8;
  }
  if (!null_or_empty(group.find("input_activations"))) refuse("it quantizes input_activations");
  if (const auto bits = w.at("num_bits").as_int64(); bits != 4 && bits != 3) {
    refuse("its weights have " + std::to_string(bits) + " bits, expected 4 or 3");
  }
  if (w.at("type").as_string() != "int" || w.at("strategy").as_string() != "group" ||
      w.at("group_size").as_int64() != kernels::kIntGroupSize || w.at("dynamic").as_bool()) {
    refuse("its weights must be static integers in groups of 128");
  }
  const bool symmetric = w.at("symmetric").as_bool();
  if (w.at("num_bits").as_int64() == 4) {
    return symmetric ? WeightFormat::kW4 : WeightFormat::kW4ZeroPoints;
  }
  if (!symmetric) refuse("its 3-bit weights have zero points");
  return WeightFormat::kW3;
}

// Refuses "layer_types" (written by newer transformers) if any layer is not plain full attention.
void refuse_other_layer_types(const JsonValue& root) {
  const auto types = root.find("layer_types");
  if (!types || types->is_null()) return;
  for (const JsonValue& t : types->elements()) {
    if (t.as_string() != "full_attention") {
      throw ConfigError("config.json has a layer of type '" + std::string(t.as_string()) +
                        "'; NanoInfer implements only 'full_attention'");
    }
  }
}

ModelConfig parse_qwen(const JsonValue& root, Architecture architecture) {
  ModelConfig c;
  c.architecture = architecture;
  // Qwen2 always has Q, K, and V biases; no config field controls them. Qwen3's "attention_bias"
  // would add one to the output projection too.
  c.attention_bias = architecture == Architecture::kQwen2;
  c.qk_norm = architecture == Architecture::kQwen3;
  if (c.qk_norm) refuse_if_set(root, "attention_bias", "biases in Qwen3's attention");
  c.hidden_size = positive_int(root, "hidden_size");
  c.intermediate_size = positive_int(root, "intermediate_size");
  c.num_layers = positive_int(root, "num_hidden_layers");
  c.num_heads = positive_int(root, "num_attention_heads");
  c.num_kv_heads = positive_int(root, "num_key_value_heads");
  c.vocab_size = positive_int(root, "vocab_size");
  c.max_position_embeddings = positive_int(root, "max_position_embeddings");

  // Qwen3Config defaults to a fixed 128, not to the quotient, so a Qwen3 config must say.
  if (root.contains("head_dim") || architecture == Architecture::kQwen3) {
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
  refuse_if_set(root, "rope_parameters", "RoPE settings outside rope_theta");
  refuse_if_set(root, "use_sliding_window", "sliding-window attention");
  refuse_if_set(root, "use_mrope", "M-RoPE");
  refuse_other_layer_types(root);
  if (const auto q = root.find("quantization_config"); q && !q->is_null()) {
    c.weight_format = parse_weight_format(*q);
  }
  return c;
}

}  // namespace

ModelConfig parse_model_config(const io::JsonValue& root) {
  try {
    if (!root.is_object()) throw ConfigError("config.json is not a JSON object");
    const auto type = root.find("model_type");
    if (!type) throw ConfigError("config.json lacks required field 'model_type'");
    if (type->as_string() == "qwen2") return parse_qwen(root, Architecture::kQwen2);
    if (type->as_string() == "qwen3") return parse_qwen(root, Architecture::kQwen3);
    throw ConfigError("config.json has model_type '" + std::string(type->as_string()) +
                      "'; NanoInfer supports only 'qwen2' and 'qwen3' so far (Llama arrives with "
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
