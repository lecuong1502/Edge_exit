// Loads the real BF16 weights of every main-matrix model and checks tensor names, shapes, dtypes,
// and checksums against the golden set from `python -m edgeexit.oracle`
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
#include "nanoinfer/model/weight_specs.h"
#include "nanoinfer/testing/golden.h"
#include "support/real_model.h"

namespace {

namespace fs = std::filesystem;
using nanoinfer::io::DType;
using nanoinfer::io::JsonDocument;
using nanoinfer::io::WeightSet;
using nanoinfer::model::ModelConfig;

class RealWeights : public ::testing::TestWithParam<const nanoinfer::test_support::RealModel*> {
 protected:
  void SetUp() override {
    const fs::path index = nanoinfer::test_support::golden_dir(*GetParam()) / "index.json";
    if (!fs::exists(index)) {
      GTEST_SKIP() << "no golden set at " << index.parent_path()
                   << "; run: uv run --group ml python -m edgeexit.oracle";
    }
    index_.emplace(JsonDocument::read_file(index));
    const auto dir = nanoinfer::test_support::real_model_dir(index_->root());
    if (!dir) {
      GTEST_SKIP() << "weights for " << index_->root().at("model_id").as_string()
                   << " are not in the HF cache";
    }
    model_dir_ = *dir;
  }

  std::optional<JsonDocument> index_;
  fs::path model_dir_;
};

TEST_P(RealWeights, ConfigMatchesTheGoldenIndex) {
  const ModelConfig c = nanoinfer::model::load_model_config(model_dir_);
  const auto g = index_->root().at("config");
  EXPECT_EQ(g.at("model_type").as_string(),
            c.architecture == nanoinfer::model::Architecture::kQwen3 ? "qwen3" : "qwen2");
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

TEST_P(RealWeights, NamesShapesAndDtypesMatchTheLayout) {
  const ModelConfig c = nanoinfer::model::load_model_config(model_dir_);
  const WeightSet w = WeightSet::open(model_dir_);
  nanoinfer::model::check_weight_files(c, w);  // Throws on any mismatch.
  // Spot checks written out by hand, independent of file_tensor_specs: the shapes of
  // docs/SPEC.md §4.1 in the transformers layout.
  using Shape = std::vector<std::int64_t>;
  const bool qwen3 = GetParam() == &nanoinfer::test_support::kQwen3;
  const std::int64_t hidden = qwen3 ? 2048 : 1536, kv = qwen3 ? 1024 : 256;
  const std::int64_t inter = qwen3 ? 6144 : 8960;
  // Per layer: 7 weights and 2 norms, and 3 biases or the 2 of QK-norm. Then the embeddings, the
  // final norm, and an LM head, which Qwen3-1.7B holds although its embeddings are tied.
  const std::size_t head = GetParam() == &nanoinfer::test_support::kNemotron ? 0 : 1;
  EXPECT_EQ(w.names().size(), 28u * (qwen3 ? 11u : 12u) + 2u + head);
  EXPECT_EQ(w.at("model.embed_tokens.weight").shape, (Shape{151936, hidden}));
  EXPECT_EQ(w.at("model.layers.0.self_attn.q_proj.weight").shape, (Shape{hidden, hidden}));
  EXPECT_EQ(w.at("model.layers.27.self_attn.k_proj.weight").shape, (Shape{kv, hidden}));
  EXPECT_EQ(w.at("model.layers.13.self_attn.o_proj.weight").shape, (Shape{hidden, hidden}));
  EXPECT_EQ(w.at("model.layers.13.mlp.gate_proj.weight").shape, (Shape{inter, hidden}));
  EXPECT_EQ(w.at("model.layers.13.mlp.down_proj.weight").shape, (Shape{hidden, inter}));
  EXPECT_EQ(w.at("model.norm.weight").shape, (Shape{hidden}));
  if (qwen3) {
    EXPECT_EQ(w.at("model.layers.0.self_attn.q_norm.weight").shape, (Shape{128}));
    EXPECT_EQ(w.at("model.layers.27.self_attn.k_norm.weight").shape, (Shape{128}));
  } else {
    EXPECT_EQ(w.at("model.layers.0.self_attn.q_proj.bias").shape, (Shape{hidden}));
    EXPECT_EQ(w.at("model.layers.27.self_attn.v_proj.bias").shape, (Shape{kv}));
  }
  if (head != 0) {
    EXPECT_EQ(w.at("lm_head.weight").shape, (Shape{151936, hidden}));
  }
  for (std::string_view name : w.names()) EXPECT_EQ(w.at(name).dtype, DType::kBF16) << name;
}

TEST_P(RealWeights, FileChecksumsMatchTheGoldenIndex) {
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

TEST_P(RealWeights, TensorBytesEqualTheGoldenParameters) {
  const WeightSet w = WeightSet::open(model_dir_);
  std::set<std::string> checked;
  for (const auto& c : index_->root().at("cases").elements()) {
    for (const auto& t : c.at("tensors").elements()) {
      const auto param = t.find("param_name");
      if (!param || !checked.emplace(param->as_string()).second) continue;
      const auto golden = nanoinfer::testing::read_golden(
          nanoinfer::test_support::golden_dir(*GetParam()) / std::string(t.at("file").as_string()));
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

INSTANTIATE_TEST_SUITE_P(MainMatrix, RealWeights,
                         ::testing::Values(&nanoinfer::test_support::kR1Distill,
                                           &nanoinfer::test_support::kNemotron,
                                           &nanoinfer::test_support::kQwen3),
                         nanoinfer::test_support::model_name);

}  // namespace
