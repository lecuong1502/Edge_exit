// The hidden states that CausalLm keeps for probes (docs/SPEC.md §6.4), on tiny random models
// (label "gpu").
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstring>
#include <stdexcept>
#include <vector>

#include "nanoinfer/device_array.h"
#include "nanoinfer/kernels/embedding.h"
#include "nanoinfer/kernels/rmsnorm.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/kv_cache.h"
#include "support/fake_model.h"

namespace {

using nanoinfer::DeviceArray;
using nanoinfer::kernels::Bf16;
using nanoinfer::model::CausalLm;
using nanoinfer::model::load_model;
using nanoinfer::runtime::KvCache;
using namespace nanoinfer::test_support;

std::vector<std::uint16_t> read(const Bf16* device, std::size_t n) {
  std::vector<std::uint16_t> host(n);
  EXPECT_EQ(cudaMemcpy(host.data(), device, n * 2, cudaMemcpyDeviceToHost), cudaSuccess);
  return host;
}

const std::vector<std::int32_t> kIds = {4, 90, 17, 3, 55};

// Layer 1 of the two-layer model is what the one-layer model, which has the same first layer,
// normalizes at its end; layer 0 is the embeddings; layer 2 is hidden().
TEST(HiddenStates, AreNumberedAsHuggingFaceNumbersThem) {
  const int rows = static_cast<int>(kIds.size());
  CausalLm two(load_model(write_runnable_qwen2("hidden_two")), 64);
  const auto one_dir = write_runnable_qwen2("hidden_one", LmHead::kOwn, 1);
  CausalLm one(load_model(one_dir), 64);
  const auto weights = load_model(one_dir);
  const int width = static_cast<int>(two.config().hidden_size);
  const std::size_t n = std::size_t(rows) * width;
  KvCache cache_two(two.config(), {.capacity = 64}), cache_one(one.config(), {.capacity = 64});
  one.forward(cache_one, cache_one.main(0), kIds, 0);
  two.forward(cache_two, cache_two.main(0), kIds, 0);
  const auto plain = read(two.hidden(), n);

  two.keep_hidden(std::vector<int>{0, 1, 2});
  two.forward(cache_two, cache_two.main(0), kIds, 0);
  EXPECT_EQ(read(two.hidden(), n), plain);  // Keeping changes no bit.
  EXPECT_EQ(read(two.hidden(2), n), plain);

  DeviceArray<Bf16> normed(n), embedded(n);
  nanoinfer::kernels::rmsnorm(two.hidden(1), reinterpret_cast<const Bf16*>(weights.final_norm.data),
                              width, rows, 1e-6f, normed.get(), nullptr);
  EXPECT_EQ(read(normed.get(), n), read(one.hidden(), n));
  DeviceArray<std::int32_t> ids(kIds.size());
  ASSERT_EQ(cudaMemcpy(ids.get(), kIds.data(), ids.bytes(), cudaMemcpyHostToDevice), cudaSuccess);
  nanoinfer::kernels::embedding(reinterpret_cast<const Bf16*>(weights.embed_tokens.data), 100,
                                width, ids.get(), rows, embedded.get(), nullptr);
  EXPECT_EQ(read(two.hidden(0), n), read(embedded.get(), n));
}

TEST(HiddenStates, AreKeptByDecodeStepsWithCudaGraphs) {
  CausalLm model(load_model(write_runnable_qwen2("hidden_graphs")), 64);
  KvCache cache(model.config(), {.capacity = 64});
  const std::size_t width = static_cast<std::size_t>(model.config().hidden_size);
  model.forward(cache, cache.main(0), std::span(kIds).first(1), 0);  // Captures a graph.
  model.keep_hidden(std::vector<int>{1});
  model.forward(cache, cache.main(0), kIds, 0);
  const auto want = read(model.hidden(1), kIds.size() * width);
  for (std::size_t i = 0; i < kIds.size(); ++i) {
    model.forward(cache, cache.main(0), std::span(kIds).subspan(i, 1), static_cast<int>(i));
    const auto got = read(model.hidden(1), width);
    EXPECT_EQ(std::memcmp(got.data(), want.data() + i * width, width * 2), 0) << i;
  }
}

TEST(HiddenStates, RefusesALayerThatDoesNotExistOrIsNotKept) {
  CausalLm model(load_model(write_runnable_qwen2("hidden_refuse")), 64);
  EXPECT_THROW(model.keep_hidden(std::vector<int>{3}), std::invalid_argument);
  EXPECT_THROW(model.keep_hidden(std::vector<int>{-1}), std::invalid_argument);
  model.keep_hidden(std::vector<int>{1});
  EXPECT_THROW(model.hidden(2), std::invalid_argument);
}

}  // namespace
