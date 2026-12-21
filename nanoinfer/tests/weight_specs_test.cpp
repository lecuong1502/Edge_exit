#include "nanoinfer/model/weight_specs.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "nanoinfer/io/safetensors.h"
#include "support/fake_model.h"

namespace {

using nanoinfer::io::WeightSet;
using nanoinfer::model::check_weight_files;
using nanoinfer::model::file_tensor_specs;
using nanoinfer::model::load_model_config;
using nanoinfer::model::WeightFormat;
using nanoinfer::model::WeightsError;
using nanoinfer::test_support::FakeTensor;
using nanoinfer::test_support::tiny_qwen2_config;
using nanoinfer::test_support::write_quantized_pair;
using nanoinfer::test_support::write_tiny_qwen2;

using Edit = std::function<void(std::vector<FakeTensor>&)>;

void expect_rejected(const std::string& name, bool tied, const Edit& edit,
                     const std::vector<std::string>& needles) {
  const auto dir = write_tiny_qwen2(name, tied, edit);
  try {
    check_weight_files(load_model_config(dir), WeightSet::open(dir));
    FAIL() << "expected WeightsError";
  } catch (const WeightsError& e) {
    for (const auto& n : needles) {
      EXPECT_NE(std::string(e.what()).find(n), std::string::npos) << n << "\n" << e.what();
    }
  }
}

FakeTensor& find(std::vector<FakeTensor>& ts, const std::string& name) {
  return *std::find_if(ts.begin(), ts.end(), [&](const FakeTensor& t) { return t.name == name; });
}

TEST(WeightSpecs, SpecsFollowTheConfig) {
  const auto c = tiny_qwen2_config();
  const auto specs = file_tensor_specs(c);
  EXPECT_EQ(specs.size(), 1u + 12u * 2u + 2u);
  EXPECT_EQ(specs.front().name, "model.embed_tokens.weight");
  EXPECT_EQ(specs.front().shape, (std::vector<std::int64_t>{10, 8}));
  EXPECT_EQ(specs[2].name, "model.layers.0.self_attn.q_proj.weight");
  EXPECT_EQ(specs[2].shape, (std::vector<std::int64_t>{8, 8}));    // [heads*head_dim, hidden]
  EXPECT_EQ(specs[4].shape, (std::vector<std::int64_t>{4, 8}));    // k_proj: [kv*head_dim, hidden]
  EXPECT_EQ(specs[12].shape, (std::vector<std::int64_t>{8, 16}));  // down_proj: [hidden, inter]
  EXPECT_EQ(specs.back().name, "lm_head.weight");
  EXPECT_EQ(file_tensor_specs(tiny_qwen2_config(/*tied=*/true)).back().name, "model.norm.weight");
}

TEST(WeightSpecs, AQwen3ModelHasQkNormAndNoBias) {
  auto c = tiny_qwen2_config();
  c.architecture = nanoinfer::model::Architecture::kQwen3;
  c.attention_bias = false;
  c.qk_norm = true;
  const auto specs = file_tensor_specs(c);
  EXPECT_EQ(specs.size(), 1u + 11u * 2u + 2u);
  for (const std::string name : {"q_norm", "k_norm"}) {
    const auto it = std::find_if(specs.begin(), specs.end(), [&](const auto& s) {
      return s.name == "model.layers.1.self_attn." + name + ".weight";
    });
    ASSERT_NE(it, specs.end()) << name;
    EXPECT_EQ(it->shape, (std::vector<std::int64_t>{c.head_dim})) << name;
  }
  EXPECT_TRUE(std::none_of(specs.begin(), specs.end(),
                           [](const auto& s) { return s.name.ends_with(".bias"); }));
}

// Qwen3-1.7B ties its embeddings, and its weight files still hold the LM head.
TEST(WeightSpecs, ATiedModelMayHoldTheEmbeddingsTwice) {
  const auto dir = write_tiny_qwen2("q2_tied_copy", true, [](std::vector<FakeTensor>& ts) {
    FakeTensor copy = find(ts, "model.embed_tokens.weight");
    copy.name = "lm_head.weight";
    ts.push_back(copy);
  });
  EXPECT_NO_THROW(check_weight_files(load_model_config(dir), WeightSet::open(dir)));
}

TEST(WeightSpecs, AcceptsMatchingWeights) {
  for (bool tied : {false, true}) {
    const auto dir = write_tiny_qwen2(tied ? "q2_ok_tied" : "q2_ok", tied);
    EXPECT_NO_THROW(check_weight_files(load_model_config(dir), WeightSet::open(dir)));
  }
}

TEST(WeightSpecs, ListsEveryProblem) {
  expect_rejected(
      "q2_bad", false,
      [](std::vector<FakeTensor>& ts) {
        std::erase_if(ts, [](const FakeTensor& t) {
          return t.name == "model.layers.1.self_attn.k_proj.bias";
        });
        auto& q = find(ts, "model.layers.0.self_attn.q_proj.weight");
        q.shape = {4, 16};  // Same bytes, wrong shape.
        auto& n = find(ts, "model.norm.weight");
        n.dtype = "F16";
        ts.push_back(
            {"model.layers.0.self_attn.rotary_emb.inv_freq", "F32", {2}, std::string(8, '\0')});
      },
      {"4 problems", "missing model.layers.1.self_attn.k_proj.bias",
       "q_proj.weight has shape [4, 16], expected [8, 8]",
       "model.norm.weight has dtype F16, expected BF16",
       "unexpected tensor model.layers.0.self_attn.rotary_emb.inv_freq"});
}

TEST(WeightSpecs, SpecsOfAnIntegerModelFollowTheCompressedTensorsLayout) {
  using nanoinfer::io::DType;
  using Shape = std::vector<std::int64_t>;
  auto c = tiny_qwen2_config();
  c.hidden_size = 256;
  c.intermediate_size = 384;
  c.head_dim = 128;  // Two heads and one KV head: q_proj is [256, 256], k_proj [128, 256].
  c.weight_format = WeightFormat::kW4ZeroPoints;
  const auto specs = file_tensor_specs(c);
  EXPECT_EQ(specs.size(), 1u + (5u + 7u * 4u) * 2u + 2u);
  auto expect = [&](const std::vector<nanoinfer::model::TensorSpec>& all, const std::string& name,
                    const Shape& shape, DType dtype) {
    const auto it = std::find_if(all.begin(), all.end(), [&](auto& s) { return s.name == name; });
    ASSERT_NE(it, all.end()) << name;
    EXPECT_EQ(it->shape, shape) << name;
    EXPECT_EQ(it->dtype, dtype) << name;
  };
  const std::string down = "model.layers.1.mlp.down_proj.weight";
  expect(specs, down + "_packed", {256, 48}, DType::kI32);
  expect(specs, down + "_scale", {256, 3}, DType::kBF16);
  expect(specs, down + "_zero_point", {32, 3}, DType::kI32);
  expect(specs, down + "_shape", {2}, DType::kI64);
  expect(specs, "model.layers.0.self_attn.q_proj.bias", {256}, DType::kBF16);
  expect(specs, "lm_head.weight", {10, 256}, DType::kBF16);

  const auto device = nanoinfer::model::device_tensor_specs(c);
  EXPECT_EQ(device.size(), 1u + (5u + 7u * 2u) * 2u + 2u);
  expect(device, down + "_packed", {256, 48}, DType::kI32);
  expect(device, down + "_groups", {256, 3}, DType::kU32);

  c.weight_format = WeightFormat::kW4;
  EXPECT_EQ(file_tensor_specs(c).size(), 1u + (5u + 7u * 3u) * 2u + 2u);

  // W3 is uploaded as the files have it: 12 words and one scale per group of 128 inputs.
  c.weight_format = WeightFormat::kW3;
  const auto w3 = file_tensor_specs(c), w3_device = nanoinfer::model::device_tensor_specs(c);
  EXPECT_EQ(w3.size(), 1u + (5u + 7u * 3u) * 2u + 2u);
  EXPECT_EQ(w3_device.size(), 1u + (5u + 7u * 2u) * 2u + 2u);
  for (const auto* specs : {&w3, &w3_device}) {
    expect(*specs, down + "_packed", {256, 36}, DType::kI32);
    expect(*specs, down + "_scale", {256, 3}, DType::kBF16);
  }
  expect(w3, down + "_shape", {2}, DType::kI64);

  c.intermediate_size = 320;  // down_proj would have a group of 64.
  EXPECT_THROW((void)file_tensor_specs(c), WeightsError);
  c.weight_format = WeightFormat::kW4;
  EXPECT_THROW((void)file_tensor_specs(c), WeightsError);
}

TEST(WeightSpecs, SpecsOfAnFp8ModelAreTheFilesOnTheDeviceToo) {
  using nanoinfer::io::DType;
  auto c = tiny_qwen2_config();
  c.hidden_size = 32;
  c.intermediate_size = 48;
  c.head_dim = 16;
  c.weight_format = WeightFormat::kFp8;
  const auto specs = file_tensor_specs(c), device = nanoinfer::model::device_tensor_specs(c);
  EXPECT_EQ(specs.size(), 1u + (5u + 7u * 2u) * 2u + 2u);
  ASSERT_EQ(device.size(), specs.size());
  for (std::size_t i = 0; i < specs.size(); ++i) {
    EXPECT_EQ(device[i].name, specs[i].name);
    EXPECT_EQ(device[i].shape, specs[i].shape) << specs[i].name;
    EXPECT_EQ(device[i].dtype, specs[i].dtype) << specs[i].name;
    const bool weight = specs[i].name.ends_with("_proj.weight");
    EXPECT_EQ(specs[i].dtype, weight ? DType::kF8E4M3 : DType::kBF16) << specs[i].name;
  }
  const auto down = std::find_if(specs.begin(), specs.end(), [](const auto& s) {
    return s.name == "model.layers.0.mlp.down_proj.weight";
  });
  ASSERT_NE(down, specs.end());
  EXPECT_EQ(down->shape, (std::vector<std::int64_t>{32, 48}));
  EXPECT_EQ((down + 1)->name, "model.layers.0.mlp.down_proj.weight_scale");
  EXPECT_EQ((down + 1)->shape, (std::vector<std::int64_t>{32, 1}));
  c.intermediate_size = 40;
  EXPECT_THROW((void)file_tensor_specs(c), WeightsError);
}

TEST(WeightSpecs, RefusesAnFp8WeightWithANan) {
  const std::string name = "model.layers.1.self_attn.k_proj.weight";
  auto check = [&](char last) {
    const auto dir = write_quantized_pair("q2_fp8_nan", "fp8", [&](auto& tensors) {
                       find(tensors, name).data.back() = last;
                     }).quantized;
    const WeightSet files = WeightSet::open(dir);
    check_weight_files(load_model_config(dir), files);
    nanoinfer::model::check_fp8_weight(files.at(name), name);
  };
  EXPECT_NO_THROW(check('\x7E'));
  EXPECT_THROW(check('\x7F'), WeightsError);
  EXPECT_THROW(check('\xFF'), WeightsError);
}

TEST(WeightSpecs, JoinsTheScalesAndZeroPointsOfAW4Layer) {
  using nanoinfer::kernels::to_float;
  // 10 outputs of 256 inputs: two groups each, and a second, partly used word of zero points.
  const std::string layer = "model.layers.0.mlp.up_proj";
  std::vector<std::uint16_t> scale;
  std::vector<std::uint32_t> zeros(4);
  auto zero = [](int o, int g) { return (o * 3 + g * 5) % 16 - 8; };
  for (int o = 0; o < 10; ++o) {
    for (int g = 0; g < 2; ++g) {
      scale.push_back(nanoinfer::kernels::to_bf16(1.0f + o + 0.5f * g).bits);
      zeros[o / 8 * 2 + g] |= std::uint32_t(zero(o, g) + 8) << (4 * (o % 8));
    }
  }
  auto files = [&](bool with_zeros) {
    auto bytes = [](const auto& v) {
      return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]));
    };
    const auto dir = nanoinfer::test_support::fresh_dir("q2_groups");
    // A one-byte tensor first, so that every other one is unaligned in the file.
    std::vector<FakeTensor> ts = {
        {"pad", "U8", {1}, "x"},
        {layer + ".weight_packed", "I32", {10, 32}, std::string(1280, '\0')},
        {layer + ".weight_scale", "BF16", {10, 2}, bytes(scale)},
        {layer + ".weight_shape", "I64", {2}, bytes(std::vector<std::int64_t>{10, 256})}};
    if (with_zeros) ts.push_back({layer + ".weight_zero_point", "I32", {2, 2}, bytes(zeros)});
    nanoinfer::test_support::write_file(dir / "model.safetensors",
                                        nanoinfer::test_support::safetensors_bytes(ts));
    return WeightSet::open(dir);
  };
  for (const bool with_zeros : {true, false}) {
    const auto groups = nanoinfer::model::w4_groups(files(with_zeros), layer);
    ASSERT_EQ(groups.size(), 20u);
    for (int o = 0; o < 10; ++o) {
      for (int g = 0; g < 2; ++g) {
        EXPECT_EQ(to_float(groups[o * 2 + g].scale), 1.0f + o + 0.5f * g) << o << ", " << g;
        EXPECT_EQ(groups[o * 2 + g].zero, with_zeros ? zero(o, g) : 0) << o << ", " << g;
      }
    }
  }
}

TEST(WeightSpecs, RefusesAWeightShapeThatIsNotTheLayersShape) {
  for (const std::string precision : {"w4-awq", "w4-gptq", "w3"}) {
    SCOPED_TRACE(precision);
    auto check = [&](std::int64_t in) {
      const auto dir = write_quantized_pair("q2_shape", precision, [&](auto& tensors) {
                         const std::vector<std::int64_t> shape = {128, in};
                         find(tensors, "model.layers.1.mlp.down_proj.weight_shape").data =
                             std::string(reinterpret_cast<const char*>(shape.data()), 16);
                       }).quantized;
      check_weight_files(load_model_config(dir), WeightSet::open(dir));
    };
    EXPECT_NO_THROW(check(256));
    try {
      check(255);
      FAIL() << "expected WeightsError";
    } catch (const WeightsError& e) {
      const std::string what = e.what();
      EXPECT_NE(what.find("(1 problems)"), std::string::npos) << what;
      EXPECT_NE(what.find("down_proj.weight_shape holds [128, 255], but the layer is [128, 256]"),
                std::string::npos)
          << what;
    }
  }
}

TEST(WeightSpecs, RefusesAnLmHeadInATiedModel) {
  expect_rejected("q2_tied_head", true,
                  [](std::vector<FakeTensor>& ts) {
                    ts.push_back({"lm_head.weight", "BF16", {10, 8}, std::string(160, '\0')});
                  },
                  {"tie_word_embeddings"});
}

}  // namespace
