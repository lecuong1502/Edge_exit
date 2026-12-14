// Loads the real R1-Distill-Qwen-1.5B weights (issue #6 acceptance) and checks tensor names,
// shapes, dtypes, and checksums against the golden set from `python -m edgeexit.oracle`
// (docs/SPEC.md §6.8). Skipped when the weights or the golden set are absent.
#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <optional>
#include <set>
#include <string>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/safetensors.h"
#include "nanoinfer/io/sha256.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/qwen2_weights.h"
#include "nanoinfer/testing/golden.h"
#include "support/real_model.h"

namespace {

namespace fs = std::filesystem;
using nanoinfer::io::DType;
using nanoinfer::io::JsonDocument;
using nanoinfer::io::WeightSet;
using nanoinfer::model::ModelConfig;

class RealWeights : public ::testing::Test {
 protected:
  void SetUp() override {
    const fs::path index = nanoinfer::test_support::golden_dir() / "index.json";
    if (!fs::exists(index)) {
      GTEST_SKIP() << "no golden set at " << index.parent_path()
                   << "; run: uv run --group ml python -m edgeexit.oracle";
    }
    index_.emplace(JsonDocument::read_file(index));
    const auto dir = nanoinfer::test_support::real_model_dir(index_->root());
    if (!dir) {
      GTEST_SKIP() << "weights for " << index_->root().at("model_id").as_string()
                   << " are not in the HF cache; set EDGEEXIT_MODEL_DIR";
    }
    model_dir_ = *dir;
  }

  std::optional<JsonDocument> index_;
  fs::path model_dir_;
};

TEST_F(RealWeights, ConfigMatchesTheGoldenIndex) {
  const ModelConfig c = nanoinfer::model::load_model_config(model_dir_);
  const auto g = index_->root().at("config");
  EXPECT_EQ(g.at("model_type").as_string(), "qwen2");
  EXPECT_EQ(c.hidden_size, g.at("hidden_size").as_int64());
  EXPECT_EQ(c.intermediate_size, g.at("intermediate_size").as_int64());
  EXPECT_EQ(c.num_layers, g.at("num_hidden_layers").as_int64());
  EXPECT_EQ(c.num_heads, g.at("num_attention_heads").as_int64());
  EXPECT_EQ(c.num_kv_heads, g.at("num_key_value_heads").as_int64());
  EXPECT_EQ(c.head_dim, g.at("head_dim").as_int64());
  EXPECT_EQ(c.vocab_size, g.at("vocab_size").as_int64());
  EXPECT_EQ(c.max_position_embeddings, g.at("max_position_embeddings").as_int64());
  EXPECT_EQ(c.rms_norm_eps, g.at("rms_norm_eps").as_double());
  EXPECT_EQ(c.rope_theta, g.at("rope_theta").as_double());
  EXPECT_EQ(c.tie_word_embeddings, g.at("tie_word_embeddings").as_bool());
}

TEST_F(RealWeights, NamesShapesAndDtypesMatchTheQwen2Layout) {
  const ModelConfig c = nanoinfer::model::load_model_config(model_dir_);
  const WeightSet w = WeightSet::open(model_dir_);
  nanoinfer::model::check_qwen2_weights(c, w, DType::kBF16);  // Throws on any mismatch.
  EXPECT_EQ(w.names().size(), nanoinfer::model::qwen2_tensor_specs(c).size());

  // Spot checks written out by hand, independent of qwen2_tensor_specs: the shapes of
  // R1-Distill-Qwen-1.5B (docs/SPEC.md §4.1) in the transformers layout.
  using Shape = std::vector<std::int64_t>;
  EXPECT_EQ(w.names().size(), 1u + 28u * 12u + 2u);  // Untied: embeddings, layers, norm, head.
  EXPECT_EQ(w.at("model.embed_tokens.weight").shape, (Shape{151936, 1536}));
  EXPECT_EQ(w.at("model.layers.0.self_attn.q_proj.weight").shape, (Shape{1536, 1536}));
  EXPECT_EQ(w.at("model.layers.0.self_attn.q_proj.bias").shape, (Shape{1536}));
  EXPECT_EQ(w.at("model.layers.27.self_attn.k_proj.weight").shape, (Shape{256, 1536}));
  EXPECT_EQ(w.at("model.layers.27.self_attn.v_proj.bias").shape, (Shape{256}));
  EXPECT_EQ(w.at("model.layers.13.self_attn.o_proj.weight").shape, (Shape{1536, 1536}));
  EXPECT_EQ(w.at("model.layers.13.mlp.gate_proj.weight").shape, (Shape{8960, 1536}));
  EXPECT_EQ(w.at("model.layers.13.mlp.down_proj.weight").shape, (Shape{1536, 8960}));
  EXPECT_EQ(w.at("model.norm.weight").shape, (Shape{1536}));
  EXPECT_EQ(w.at("lm_head.weight").shape, (Shape{151936, 1536}));
  for (std::string_view name : w.names()) EXPECT_EQ(w.at(name).dtype, DType::kBF16) << name;
}

TEST_F(RealWeights, FileChecksumsMatchTheGoldenIndex) {
  const auto sums = index_->root().at("checkpoint_sha256");
  const WeightSet w = WeightSet::open(model_dir_);
  std::set<std::string> files;
  for (const auto& f : w.files()) files.insert(f.path().filename().string());
  std::set<std::string> listed;
  for (const auto& [name, sha] : sums.members()) {
    listed.emplace(name);
    EXPECT_EQ(nanoinfer::io::sha256_file_hex(model_dir_ / name), sha.as_string()) << name;
  }
  EXPECT_EQ(files, listed);
}

TEST_F(RealWeights, TensorBytesEqualTheGoldenParameters) {
  const WeightSet w = WeightSet::open(model_dir_);
  std::set<std::string> checked;
  for (const auto& c : index_->root().at("cases").elements()) {
    for (const auto& t : c.at("tensors").elements()) {
      const auto param = t.find("param_name");
      if (!param || !checked.emplace(param->as_string()).second) continue;
      const auto golden = nanoinfer::testing::read_golden(nanoinfer::test_support::golden_dir() /
                                                          std::string(t.at("file").as_string()));
      const auto& view = w.at(param->as_string());
      ASSERT_EQ(golden.dtype, nanoinfer::testing::GoldenDtype::kBF16) << param->as_string();
      EXPECT_EQ(view.dtype, DType::kBF16);
      EXPECT_EQ(view.shape, golden.shape) << param->as_string();
      ASSERT_EQ(view.data.size(), golden.bytes.size()) << param->as_string();
      EXPECT_EQ(std::memcmp(view.data.data(), golden.bytes.data(), golden.bytes.size()), 0)
          << param->as_string();
    }
  }
  EXPECT_GE(checked.size(), 6u);  // Embeddings, LM head, and layer-0 norm and MLP.
}

}  // namespace
