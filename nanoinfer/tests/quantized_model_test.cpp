// The Qwen2 graph with quantized linear layers on a tiny random model (label "gpu"). The real
// models are in causal_lm_test.cpp and kernels/quantized_layers_test.cpp.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <ostream>
#include <string>
#include <vector>

#include "kernels/support.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/kv_cache.h"
#include "support/fake_model.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::model::CausalLm;
using nanoinfer::model::load_model;
using nanoinfer::runtime::KvCache;

// The logits of every position of `ids`, `step` tokens per call.
std::vector<float> logits(CausalLm& m, const std::vector<std::int32_t>& ids, int step) {
  KvCache cache(m.config(), {.capacity = 64});
  std::vector<float> out;
  const int n = static_cast<int>(ids.size());
  for (int i = 0; i < n; i += step) {
    const int rows = std::min(step, n - i);
    m.forward(cache, cache.main(0), std::span(ids).subspan(i, rows), i);
    std::vector<float> z(std::size_t(rows) * m.config().vocab_size);
    cuda_ok(
        cudaMemcpy(z.data(), m.logits(0, rows), z.size() * sizeof(float), cudaMemcpyDeviceToHost));
    out.insert(out.end(), z.begin(), z.end());
  }
  return out;
}

class QuantizedModel : public ::testing::TestWithParam<const char*> {
 protected:
  const std::vector<std::int32_t> ids_ = [] {
    std::vector<std::int32_t> v(40);
    for (int i = 0; i < 40; ++i) v[i] = i * 17 % 100;
    return v;
  }();
};

// Its inputs are not quantized, so the BF16 twin computes the same function.
using IntegerModel = QuantizedModel;

// The BF16 twin holds the same weights exactly, so only the order of the sums differs. A layout
// or packing mistake anywhere in the graph would change the logits by far more.
TEST_P(IntegerModel, ComputesWhatItsDequantizedTwinDoes) {
  const QuantizedPair dirs = write_quantized_pair("twin", GetParam());
  CausalLm quantized(load_model(dirs.quantized), 64), bf16(load_model(dirs.bf16), 64);
  const auto got = logits(quantized, ids_, kMaxRows), want = logits(bf16, ids_, kMaxRows);
  ASSERT_EQ(got.size(), want.size());
  double norm = 0, error = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_TRUE(std::isfinite(want[i])) << i;
    norm += double(want[i]) * want[i];
    error += double(got[i] - want[i]) * (got[i] - want[i]);
  }
  std::cout << "  relative error of the logits " << std::sqrt(error / norm) << "\n";
  EXPECT_LT(std::sqrt(error / norm), 0.01);
  // The model is not degenerate: every position has its own logits.
  const std::size_t vocab = bf16.config().vocab_size;
  for (std::size_t i = 1; i < ids_.size(); ++i) {
    EXPECT_FALSE(same_bits(slice(want, (i - 1) * vocab, vocab), slice(want, i * vocab, vocab)))
        << "position " << i;
  }
}

TEST_P(QuantizedModel, PrefillDecodeAndCudaGraphsGiveTheSameBits) {
  const QuantizedPair dirs = write_quantized_pair("bits", GetParam());
  CausalLm graphs(load_model(dirs.quantized), 64),
      direct(load_model(dirs.quantized), 64, CausalLm::Launch::kDirect);
  const auto decode = logits(graphs, ids_, 1);
  EXPECT_GT(graphs.cuda_graph_count(), 0u);
  EXPECT_TRUE(same_bits(logits(direct, ids_, 1), decode));
  EXPECT_TRUE(same_bits(logits(graphs, ids_, 7), decode));
  EXPECT_TRUE(same_bits(logits(graphs, ids_, kMaxRows), decode));
}

TEST_P(QuantizedModel, KnowsItsSizeBeforeUploadingAndIsSmallerThanBf16) {
  const QuantizedPair dirs = write_quantized_pair("size", GetParam());
  const std::size_t bytes = nanoinfer::model::model_weight_bytes(dirs.quantized);
  EXPECT_EQ(bytes, load_model(dirs.quantized).storage.allocated_bytes());
  EXPECT_LT(bytes, nanoinfer::model::model_weight_bytes(dirs.bf16) * 2 / 3);
}

// Where the graph must quantize the input of FP8 layers. The golden tolerances are too wide to
// tell, so this makes one channel of that input so large that every other one is quantized to
// exactly 0, and gives the layers no weight on that channel: they must then act as if all their
// weights were 0.
struct InputSite {
  const char* name;
  const char* loud;  // The tensor of layer 0 that makes channel 0 of the input large.
  std::vector<const char*> readers;
  std::vector<int> loud_channels;
};
void PrintTo(const InputSite& site, std::ostream* os) { *os << site.name; }

class Fp8InputSite : public ::testing::TestWithParam<InputSite> {
 protected:
  // The logits with the loud channel or without it, and with the readers' weights or without them.
  std::vector<float> run(bool loud, bool readers_are_zero) const {
    const InputSite& site = GetParam();
    const auto dirs = write_quantized_pair("fp8_input_site", "fp8", [&](auto& tensors) {
      for (FakeTensor& t : tensors) {
        if (loud && t.name == std::string("model.layers.0.") + site.loud) {
          const Bf16 huge = nanoinfer::kernels::to_bf16(0x1p60f);
          std::memcpy(t.data.data(), &huge, sizeof huge);
        }
        for (const char* reader : site.readers) {
          if (t.name != std::string("model.layers.0.") + reader + ".weight") continue;
          const std::int64_t in = t.shape[1];
          for (std::size_t i = 0; i < t.data.size(); ++i) {
            const bool is_loud =
                std::ranges::count(site.loud_channels, static_cast<int>(i % in)) != 0;
            if (readers_are_zero || is_loud) t.data[i] = 0;
          }
        }
      }
    });
    CausalLm m(load_model(dirs.quantized), 64);
    std::vector<std::int32_t> ids(20);
    std::iota(ids.begin(), ids.end(), 30);
    return logits(m, ids, kMaxRows);
  }
};

TEST_P(Fp8InputSite, IsQuantized) {
  const auto got = run(/*loud=*/true, /*readers_are_zero=*/false);
  for (const float v : got) ASSERT_TRUE(std::isfinite(v));
  EXPECT_TRUE(same_bits(got, run(true, true)));
  // It is the quantization that silences the readers: without the loud channel they do matter.
  EXPECT_FALSE(same_bits(run(false, false), run(false, true)));
}

INSTANTIATE_TEST_SUITE_P(
    Tiny, Fp8InputSite,
    ::testing::Values(
        InputSite{"qkv",
                  "input_layernorm.weight",
                  {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"},
                  {0}},
        // Heads 0 and 1 share the first KV head, so channel 0 of V reaches channels 0 and 32.
        InputSite{"o", "self_attn.v_proj.weight_scale", {"self_attn.o_proj"}, {0, 32}},
        InputSite{"gate_and_up",
                  "post_attention_layernorm.weight",
                  {"mlp.gate_proj", "mlp.up_proj"},
                  {0}},
        InputSite{"down", "mlp.up_proj.weight_scale", {"mlp.down_proj"}, {0}}),
    [](const auto& info) { return std::string(info.param.name); });

INSTANTIATE_TEST_SUITE_P(Tiny, IntegerModel, ::testing::Values("w4-awq", "w4-gptq", "w3"),
                         precision_name);
INSTANTIATE_TEST_SUITE_P(Tiny, QuantizedModel, ::testing::Values("w4-awq", "w4-gptq", "w3", "fp8"),
                         precision_name);

}  // namespace
