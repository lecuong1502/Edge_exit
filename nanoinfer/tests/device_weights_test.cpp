// Uploads weights to the GPU and reads them back (label "gpu").
#include "nanoinfer/model/device_weights.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/safetensors.h"
#include "support/fake_qwen2.h"
#include "support/real_model.h"

namespace {

using nanoinfer::io::WeightSet;
using nanoinfer::model::DeviceTensor;
using nanoinfer::model::DeviceWeights;
using nanoinfer::model::load_qwen2;
using nanoinfer::model::Qwen2Weights;
using nanoinfer::model::TensorSpec;

// Two tensors of the tiny model: 16 and 160 bytes.
const std::vector<TensorSpec> kNormAndEmbeddings = {{"model.norm.weight", {8}},
                                                    {"model.embed_tokens.weight", {10, 8}}};

DeviceWeights::Source from(const WeightSet& files) {
  return [&files](const TensorSpec& spec) { return files.at(spec.name).data; };
}

std::vector<std::byte> read_back(const DeviceTensor& t) {
  std::vector<std::byte> host(t.bytes);
  EXPECT_EQ(cudaMemcpy(host.data(), t.data, t.bytes, cudaMemcpyDeviceToHost), cudaSuccess);
  return host;
}

// Every tensor is 256-byte aligned and holds exactly the bytes of its weight file.
void expect_matches_files(const Qwen2Weights& w, const WeightSet& files) {
  std::vector<std::string> names;
  for (const auto& spec : nanoinfer::model::qwen2_tensor_specs(w.config)) {
    names.push_back(spec.name);
  }
  ASSERT_EQ(w.storage.size(), names.size());
  for (const std::string& name : names) {
    const DeviceTensor& d = w.storage.at(name);
    const auto& h = files.at(name);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(d.data) % DeviceWeights::kAlignment, 0u) << name;
    EXPECT_EQ(d.dtype, h.dtype) << name;
    EXPECT_EQ(d.shape, h.shape) << name;
    ASSERT_EQ(d.bytes, h.data.size()) << name;
    EXPECT_EQ(std::memcmp(read_back(d).data(), h.data.data(), d.bytes), 0) << name;
  }
}

TEST(DeviceWeights, UploadsATinyQwen2ModelExactly) {
  const auto dir = nanoinfer::test_support::write_tiny_qwen2("dev_tiny");
  const Qwen2Weights w = load_qwen2(dir);
  expect_matches_files(w, WeightSet::open(dir));
  ASSERT_EQ(w.layers.size(), 2u);
  EXPECT_EQ(w.layers[1].k_proj.bias->data,
            w.storage.at("model.layers.1.self_attn.k_proj.bias").data);
  EXPECT_EQ(w.lm_head.data, w.storage.at("lm_head.weight").data);
  EXPECT_NE(w.lm_head.data, w.embed_tokens.data);
}

// The memory check before loading must ask for exactly what loading allocates.
TEST(DeviceWeights, KnowsTheSizeOfAModelBeforeUploadingIt) {
  for (const bool tied : {false, true}) {
    const auto dir = nanoinfer::test_support::write_tiny_qwen2("dev_size", tied);
    EXPECT_EQ(nanoinfer::model::qwen2_weight_bytes(dir), load_qwen2(dir).storage.allocated_bytes());
  }
  EXPECT_EQ(DeviceWeights::bytes_needed(kNormAndEmbeddings), 2 * DeviceWeights::kAlignment);
}

TEST(DeviceWeights, TiedLmHeadSharesTheEmbeddings) {
  const auto dir = nanoinfer::test_support::write_tiny_qwen2("dev_tied", /*tied=*/true);
  const Qwen2Weights w = load_qwen2(dir);
  expect_matches_files(w, WeightSet::open(dir));
  EXPECT_EQ(w.lm_head.data, w.embed_tokens.data);
}

TEST(DeviceWeights, RefusesMissingOrRepeatedNamesAndWrongSizes) {
  const auto dir = nanoinfer::test_support::write_tiny_qwen2("dev_names");
  const WeightSet files = WeightSet::open(dir);
  const TensorSpec norm = kNormAndEmbeddings[0];
  auto upload = [&](const std::vector<TensorSpec>& specs) {
    (void)DeviceWeights::upload(specs, from(files));
  };
  EXPECT_NO_THROW(upload({norm}));
  EXPECT_THROW(upload({norm, {"nope", {8}}}), std::runtime_error);
  EXPECT_THROW(upload({norm, norm}), std::runtime_error);
  EXPECT_THROW(upload({{"model.norm.weight", {9}}}), std::runtime_error);
}

TEST(DeviceWeights, PaddingIsZero) {
  const auto dir = nanoinfer::test_support::write_tiny_qwen2("dev_pad");
  const WeightSet files = WeightSet::open(dir);
  const DeviceWeights d = DeviceWeights::upload(kNormAndEmbeddings, from(files));
  EXPECT_EQ(d.allocated_bytes(), 2 * DeviceWeights::kAlignment);  // 16 B and 160 B, padded.
  std::vector<std::byte> all(d.allocated_bytes());
  ASSERT_EQ(
      cudaMemcpy(all.data(), d.at("model.norm.weight").data, all.size(), cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (std::size_t i = 16; i < DeviceWeights::kAlignment; ++i) {
    ASSERT_EQ(all[i], std::byte{0}) << i;
  }
}

TEST(DeviceWeights, UploadsRealR1DistillQwenExactly) {
  const auto index_path = nanoinfer::test_support::golden_dir() / "index.json";
  if (!std::filesystem::exists(index_path)) GTEST_SKIP() << "no golden set";
  const auto index = nanoinfer::io::JsonDocument::read_file(index_path);
  const auto dir = nanoinfer::test_support::real_model_dir(index.root());
  if (!dir) GTEST_SKIP() << "weights not in the HF cache; set EDGEEXIT_MODEL_DIR";
  const Qwen2Weights w = load_qwen2(*dir);
  EXPECT_EQ(w.layers.size(), 28u);
  expect_matches_files(w, WeightSet::open(*dir));
  std::cout << "uploaded " << (w.storage.allocated_bytes() >> 20) << " MiB\n";
}

}  // namespace
