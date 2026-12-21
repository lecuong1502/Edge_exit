// The Qwen2 graph with W4 and W3 linear layers on a tiny random model (label "gpu"). The real
// models are in qwen2_test.cpp and kernels/quantized_layers_test.cpp.
#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "kernels/support.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/model/qwen2.h"
#include "nanoinfer/runtime/kv_cache.h"
#include "support/fake_qwen2.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::model::load_qwen2;
using nanoinfer::model::Qwen2;
using nanoinfer::runtime::KvCache;

// The logits of every position of `ids`, `step` tokens per call.
std::vector<float> logits(Qwen2& m, const std::vector<std::int32_t>& ids, int step) {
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

// The BF16 twin holds the same weights exactly, so only the order of the sums differs. A layout
// or packing mistake anywhere in the graph would change the logits by far more.
TEST_P(QuantizedModel, ComputesWhatItsDequantizedTwinDoes) {
  const QuantizedPair dirs = write_quantized_pair("twin", GetParam());
  Qwen2 quantized(load_qwen2(dirs.quantized), 64), bf16(load_qwen2(dirs.bf16), 64);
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
  Qwen2 graphs(load_qwen2(dirs.quantized), 64),
      direct(load_qwen2(dirs.quantized), 64, Qwen2::Launch::kDirect);
  const auto decode = logits(graphs, ids_, 1);
  EXPECT_GT(graphs.cuda_graph_count(), 0u);
  EXPECT_TRUE(same_bits(logits(direct, ids_, 1), decode));
  EXPECT_TRUE(same_bits(logits(graphs, ids_, 7), decode));
  EXPECT_TRUE(same_bits(logits(graphs, ids_, kMaxRows), decode));
}

TEST_P(QuantizedModel, KnowsItsSizeBeforeUploadingAndIsSmallerThanBf16) {
  const QuantizedPair dirs = write_quantized_pair("size", GetParam());
  const std::size_t bytes = nanoinfer::model::qwen2_weight_bytes(dirs.quantized);
  EXPECT_EQ(bytes, load_qwen2(dirs.quantized).storage.allocated_bytes());
  EXPECT_LT(bytes, nanoinfer::model::qwen2_weight_bytes(dirs.bf16) / 2);
}

INSTANTIATE_TEST_SUITE_P(Tiny, QuantizedModel, ::testing::Values("w4-awq", "w4-gptq", "w3"),
                         precision_name);

}  // namespace
