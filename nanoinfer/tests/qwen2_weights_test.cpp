#include "nanoinfer/model/qwen2_weights.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "nanoinfer/io/safetensors.h"
#include "support/fake_qwen2.h"

namespace {

using nanoinfer::io::WeightSet;
using nanoinfer::model::check_qwen2_weights;
using nanoinfer::model::load_model_config;
using nanoinfer::model::qwen2_tensor_specs;
using nanoinfer::model::WeightsError;
using nanoinfer::test_support::FakeTensor;
using nanoinfer::test_support::tiny_qwen2_config;
using nanoinfer::test_support::write_tiny_qwen2;

using Edit = std::function<void(std::vector<FakeTensor>&)>;

void expect_rejected(const std::string& name, bool tied, const Edit& edit,
                     const std::vector<std::string>& needles) {
  const auto dir = write_tiny_qwen2(name, tied, edit);
  try {
    check_qwen2_weights(load_model_config(dir), WeightSet::open(dir));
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

TEST(Qwen2Weights, SpecsFollowTheConfig) {
  const auto c = tiny_qwen2_config();
  const auto specs = qwen2_tensor_specs(c);
  EXPECT_EQ(specs.size(), 1u + 12u * 2u + 2u);
  EXPECT_EQ(specs.front().name, "model.embed_tokens.weight");
  EXPECT_EQ(specs.front().shape, (std::vector<std::int64_t>{10, 8}));
  EXPECT_EQ(specs[2].name, "model.layers.0.self_attn.q_proj.weight");
  EXPECT_EQ(specs[2].shape, (std::vector<std::int64_t>{8, 8}));    // [heads*head_dim, hidden]
  EXPECT_EQ(specs[4].shape, (std::vector<std::int64_t>{4, 8}));    // k_proj: [kv*head_dim, hidden]
  EXPECT_EQ(specs[12].shape, (std::vector<std::int64_t>{8, 16}));  // down_proj: [hidden, inter]
  EXPECT_EQ(specs.back().name, "lm_head.weight");
  EXPECT_EQ(qwen2_tensor_specs(tiny_qwen2_config(/*tied=*/true)).back().name, "model.norm.weight");
}

TEST(Qwen2Weights, AcceptsMatchingWeights) {
  for (bool tied : {false, true}) {
    const auto dir = write_tiny_qwen2(tied ? "q2_ok_tied" : "q2_ok", tied);
    EXPECT_NO_THROW(check_qwen2_weights(load_model_config(dir), WeightSet::open(dir)));
  }
}

TEST(Qwen2Weights, ListsEveryProblem) {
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

TEST(Qwen2Weights, RefusesAnLmHeadInATiedModel) {
  expect_rejected("q2_tied_head", true,
                  [](std::vector<FakeTensor>& ts) {
                    ts.push_back({"lm_head.weight", "BF16", {10, 8}, std::string(160, '\0')});
                  },
                  {"tie_word_embeddings"});
}

}  // namespace
