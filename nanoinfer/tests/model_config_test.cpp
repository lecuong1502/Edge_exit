#include "nanoinfer/model/config.h"

#include <gtest/gtest.h>

#include <string>

#include "nanoinfer/io/json.h"
#include "support/safetensors_builder.h"

namespace {

using nanoinfer::io::JsonDocument;
using nanoinfer::model::Architecture;
using nanoinfer::model::ConfigError;
using nanoinfer::model::ModelConfig;
using nanoinfer::model::parse_model_config;
using nanoinfer::model::WeightFormat;

// R1-Distill-Qwen-1.5B's config.json at revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562.
constexpr const char* kR1Distill = R"({
  "architectures": ["Qwen2ForCausalLM"], "attention_dropout": 0.0, "bos_token_id": 151643,
  "eos_token_id": 151643, "hidden_act": "silu", "hidden_size": 1536, "initializer_range": 0.02,
  "intermediate_size": 8960, "max_position_embeddings": 131072, "max_window_layers": 21,
  "model_type": "qwen2", "num_attention_heads": 12, "num_hidden_layers": 28,
  "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 10000, "sliding_window": 4096,
  "tie_word_embeddings": false, "torch_dtype": "bfloat16", "transformers_version": "4.44.0",
  "use_cache": true, "use_mrope": false, "use_sliding_window": false, "vocab_size": 151936})";

// Qwen3-1.7B's config.json at revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.
constexpr const char* kQwen3 = R"({
  "architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
  "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
  "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 6144,
  "max_position_embeddings": 40960, "max_window_layers": 28, "model_type": "qwen3",
  "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000, "sliding_window": null,
  "tie_word_embeddings": true, "torch_dtype": "bfloat16", "transformers_version": "4.51.0",
  "use_cache": true, "use_sliding_window": false, "vocab_size": 151936})";

ModelConfig parse(const std::string& text) {
  return parse_model_config(JsonDocument::parse(text).root());
}

// `config` with `field` replaced by `value` (raw JSON), or removed if `value` is empty.
std::string with(const std::string& field, const std::string& value,
                 const char* config = kR1Distill) {
  auto doc = JsonDocument::parse(config);
  nanoinfer::io::JsonWriter w;
  w.begin_object();
  bool seen = false;
  for (const auto& [k, v] : doc.root().members()) {
    if (k == field) {
      seen = true;
      if (value.empty()) continue;
    }
    w.key(k);
    // Re-emit scalars; this config has only scalars and one array of strings.
    if (k == field) {
      w.value(std::string_view("__RAW__"));
    } else if (v.is_string()) {
      w.value(v.as_string());
    } else if (v.is_bool()) {
      w.value(v.as_bool());
    } else if (v.is_integer()) {
      w.value(v.as_int64());
    } else if (v.is_number()) {
      w.value(v.as_double());
    } else if (v.is_null()) {
      w.null();
    } else {
      w.begin_array().value(v[0].as_string()).end_array();
    }
  }
  if (!seen && !value.empty()) w.key(field).value(std::string_view("__RAW__"));
  w.end_object();
  std::string s = w.finish();
  const auto pos = s.find("\"__RAW__\"");
  if (pos != std::string::npos) s.replace(pos, 9, value);
  return s;
}

void expect_refused(const std::string& text, const std::string& needle) {
  try {
    (void)parse(text);
    FAIL() << "expected ConfigError containing '" << needle << "'";
  } catch (const ConfigError& e) {
    EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
  }
}

TEST(ModelConfig, ParsesR1DistillQwen) {
  const ModelConfig c = parse(kR1Distill);
  EXPECT_EQ(c.architecture, Architecture::kQwen2);
  EXPECT_EQ(c.hidden_size, 1536);
  EXPECT_EQ(c.intermediate_size, 8960);
  EXPECT_EQ(c.num_layers, 28);
  EXPECT_EQ(c.num_heads, 12);
  EXPECT_EQ(c.num_kv_heads, 2);
  EXPECT_EQ(c.head_dim, 128);
  EXPECT_EQ(c.q_dim(), 1536);
  EXPECT_EQ(c.kv_dim(), 256);
  EXPECT_EQ(c.vocab_size, 151936);
  EXPECT_EQ(c.max_position_embeddings, 131072);
  EXPECT_DOUBLE_EQ(c.rms_norm_eps, 1e-6);
  EXPECT_DOUBLE_EQ(c.rope_theta, 10000.0);  // Written as an integer in this config.
  EXPECT_FALSE(c.tie_word_embeddings);
  EXPECT_TRUE(c.attention_bias);
  EXPECT_FALSE(c.qk_norm);
}

TEST(ModelConfig, ParsesQwen3) {
  const ModelConfig c = parse(kQwen3);
  EXPECT_EQ(c.architecture, Architecture::kQwen3);
  EXPECT_EQ(c.hidden_size, 2048);
  EXPECT_EQ(c.num_heads, 16);
  EXPECT_EQ(c.num_kv_heads, 8);
  EXPECT_EQ(c.head_dim, 128);
  EXPECT_EQ(c.q_dim(), 2048);
  EXPECT_EQ(c.kv_dim(), 1024);
  EXPECT_DOUBLE_EQ(c.rope_theta, 1e6);
  EXPECT_TRUE(c.tie_word_embeddings);
  EXPECT_FALSE(c.attention_bias);
  EXPECT_TRUE(c.qk_norm);
}

TEST(ModelConfig, RefusesAQwen3ConfigItWouldMisread) {
  // Without head_dim, transformers takes 128, whatever hidden_size and the heads are.
  expect_refused(with("head_dim", "", kQwen3), "head_dim");
  expect_refused(with("attention_bias", "true", kQwen3), "attention_bias");
  expect_refused(with("use_sliding_window", "true", kQwen3), "use_sliding_window");
}

TEST(ModelConfig, AcceptsOnlyFullAttentionLayers) {
  for (const char* config : {kR1Distill, kQwen3}) {
    EXPECT_NO_THROW(parse(with("layer_types", R"(["full_attention", "full_attention"])", config)));
    expect_refused(with("layer_types", R"(["full_attention", "sliding_attention"])", config),
                   "sliding_attention");
  }
}

TEST(ModelConfig, ReadsTiedEmbeddingsAndRopeTheta) {
  // OpenReasoning-Nemotron-1.5B differs here, and writes nulls for unused features.
  EXPECT_TRUE(parse(with("tie_word_embeddings", "true")).tie_word_embeddings);
  EXPECT_DOUBLE_EQ(parse(with("rope_theta", "1000000.0")).rope_theta, 1e6);
  EXPECT_NO_THROW(parse(with("rope_scaling", "null")));
}

TEST(ModelConfig, UsesQwen2DefaultsForOptionalFields) {
  EXPECT_DOUBLE_EQ(parse(with("rope_theta", "")).rope_theta, 10000.0);
  EXPECT_DOUBLE_EQ(parse(with("rms_norm_eps", "")).rms_norm_eps, 1e-6);
  EXPECT_FALSE(parse(with("tie_word_embeddings", "")).tie_word_embeddings);
  EXPECT_NO_THROW(parse(with("hidden_act", "")));
}

TEST(ModelConfig, HonoursAnExplicitHeadDim) {
  EXPECT_EQ(parse(with("head_dim", "64")).head_dim, 64);
  EXPECT_EQ(parse(with("head_dim", "64")).q_dim(), 768);
}

TEST(ModelConfig, RefusesMissingOrBadShapes) {
  expect_refused(with("hidden_size", ""), "hidden_size");
  expect_refused(with("num_hidden_layers", "0"), "num_hidden_layers");
  expect_refused(with("vocab_size", "-5"), "vocab_size");
  expect_refused(with("intermediate_size", "8960.5"), "intermediate_size");
  expect_refused(with("num_key_value_heads", "5"), "num_key_value_heads");  // 12 % 5 != 0.
  expect_refused(with("num_attention_heads", "7"), "num_attention_heads");  // 1536 % 7 != 0.
  expect_refused(with("hidden_size", "4294967296"), "hidden_size");         // Over int32.
  expect_refused(with("rms_norm_eps", "0"), "rms_norm_eps");
}

TEST(ModelConfig, RefusesFeaturesTheEngineDoesNotImplement) {
  expect_refused(with("model_type", "\"llama\""), "model_type 'llama'");
  expect_refused(with("model_type", ""), "model_type");
  expect_refused(with("hidden_act", "\"gelu\""), "hidden_act");
  expect_refused(with("rope_scaling", R"({"type": "yarn", "factor": 4.0})"), "rope_scaling");
  // Newer transformers moves rope_theta here; ignoring it would leave the default theta.
  expect_refused(with("rope_parameters", R"({"rope_type": "default", "rope_theta": 1000000})"),
                 "rope_parameters");
  expect_refused(with("use_sliding_window", "true"), "use_sliding_window");
  expect_refused(with("use_mrope", "true"), "use_mrope");
}

// What `python -m edgeexit.quant build` writes for w4-gptq; w4-awq is not symmetric, and w3 has 3
// bits.
std::string int_config(const std::string& symmetric, const std::string& bits = "4") {
  return R"({"config_groups": {"group_0": {"format": "pack-quantized", "input_activations": null,
    "output_activations": null, "targets": ["Linear"], "weights": {"actorder": "static",
    "dynamic": false, "group_size": 128, "num_bits": )" +
         bits + R"(, "observer": "imatrix_mse",
    "strategy": "group", "symmetric": )" +
         symmetric + R"(, "type": "int"}}},
    "format": "pack-quantized", "ignore": ["lm_head"], "kv_cache_scheme": null,
    "quant_method": "compressed-tensors", "quantization_status": "compressed",
    "sparsity_config": {}, "transform_config": {}, "version": "0.21.0"})";
}

// What it writes for fp8.
const std::string kFp8Config = R"({"config_groups": {"group_0": {"format": "float-quantized",
    "input_activations": {"dynamic": true, "group_size": null, "num_bits": 8, "strategy": "token",
    "symmetric": true, "type": "float"}, "output_activations": null, "targets": ["Linear"],
    "weights": {"dynamic": false, "group_size": null, "num_bits": 8,
    "observer": "memoryless_minmax", "strategy": "channel", "symmetric": true, "type": "float"}}},
    "format": "float-quantized", "ignore": ["lm_head"], "kv_cache_scheme": null,
    "quant_method": "compressed-tensors", "quantization_status": "compressed",
    "sparsity_config": {}, "transform_config": {}, "version": "0.21.0"})";

TEST(ModelConfig, ReadsTheWeightFormatOfAQuantizedModel) {
  auto format = [](const std::string& q) {
    return parse(with("quantization_config", q)).weight_format;
  };
  EXPECT_EQ(parse(kR1Distill).weight_format, WeightFormat::kBf16);
  EXPECT_EQ(format("null"), WeightFormat::kBf16);
  EXPECT_EQ(format(int_config("true")), WeightFormat::kW4);
  EXPECT_EQ(format(int_config("false")), WeightFormat::kW4ZeroPoints);
  EXPECT_EQ(format(int_config("true", "3")), WeightFormat::kW3);
  EXPECT_EQ(format(kFp8Config), WeightFormat::kFp8);
}

TEST(ModelConfig, RefusesAQuantizationItWouldMisread) {
  auto refused = [](const std::string& from, const std::string& to, const std::string& needle) {
    std::string q = int_config("true");
    const auto pos = q.find(from);
    ASSERT_NE(pos, std::string::npos) << from;
    q.replace(pos, from.size(), to);
    expect_refused(with("quantization_config", q), needle);
  };
  refused("\"num_bits\": 4", "\"num_bits\": 2", "expected 4 or 3");
  expect_refused(with("quantization_config", int_config("false", "3")),
                 "3-bit weights have zero points");
  refused("\"group_size\": 128", "\"group_size\": 32", "groups of 128");
  refused("\"strategy\": \"group\"", "\"strategy\": \"channel\"", "groups of 128");
  refused("\"dynamic\": false", "\"dynamic\": true", "groups of 128");
  refused("\"type\": \"int\"", "\"type\": \"float\"", "groups of 128");
  refused("\"input_activations\": null", "\"input_activations\": {\"num_bits\": 8}",
          "input_activations");
  refused("\"targets\": [\"Linear\"]", "\"targets\": [\"re:.*mlp.*\"]", "Linear");
  refused("\"ignore\": [\"lm_head\"]", "\"ignore\": []", "lm_head");
  refused("\"kv_cache_scheme\": null", "\"kv_cache_scheme\": {\"num_bits\": 8}", "kv_cache_scheme");
  refused("\"quantization_status\": \"compressed\"", "\"quantization_status\": \"frozen\"",
          "frozen");
  refused("\"quant_method\": \"compressed-tensors\"", "\"quant_method\": \"gptq\"", "'gptq'");
  refused("\"format\": \"pack-quantized\", \"ignore\"",
          "\"format\": \"float-quantized\", \"ignore\"",
          "FP8 weights must have a scale per channel");
  refused("\"format\": \"pack-quantized\", \"ignore\"", "\"format\": \"dense\", \"ignore\"",
          "format is 'dense'");
  refused(", \"type\": \"int\"", "", "type");
}

TEST(ModelConfig, RefusesAnFp8QuantizationItWouldMisread) {
  auto refused = [](const std::string& from, const std::string& to, const std::string& needle) {
    std::string q = kFp8Config;
    const auto pos = q.find(from);
    ASSERT_NE(pos, std::string::npos) << from;
    q.replace(pos, from.size(), to);
    expect_refused(with("quantization_config", q), needle);
  };
  refused("\"strategy\": \"channel\"", "\"strategy\": \"tensor\"", "scale per channel");
  refused("\"strategy\": \"token\"", "\"strategy\": \"tensor\"", "dynamic scale per token");
  refused("\"dynamic\": true", "\"dynamic\": false", "dynamic scale per token");
  refused("\"num_bits\": 8, \"strategy\": \"token\"", "\"num_bits\": 16, \"strategy\": \"token\"",
          "dynamic scale per token");
  refused("\"output_activations\": null", "\"output_activations\": {\"num_bits\": 8}",
          "output_activations");
  refused("\"input_activations\": {",
          "\"input_activations\": {\"scale_dtype\": \"torch.float32\", ", "scale_dtype");
}

TEST(ModelConfig, LoadNamesTheFile) {
  const auto dir = nanoinfer::test_support::fresh_dir("config_load");
  EXPECT_THROW((void)nanoinfer::model::load_model_config(dir), std::runtime_error);
  nanoinfer::test_support::write_file(dir / "config.json", with("hidden_size", ""));
  try {
    (void)nanoinfer::model::load_model_config(dir);
    FAIL();
  } catch (const ConfigError& e) {
    EXPECT_NE(std::string(e.what()).find("config.json"), std::string::npos) << e.what();
  }
  nanoinfer::test_support::write_file(dir / "config.json", kR1Distill);
  EXPECT_EQ(nanoinfer::model::load_model_config(dir).num_layers, 28);
}

}  // namespace
