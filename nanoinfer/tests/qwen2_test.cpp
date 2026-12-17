// T2 (docs/SPEC.md §9): the Qwen2 graph on the real R1-Distill-Qwen-1.5B weights against the
// golden model cases, plus prefill/decode identity (label "gpu"). Skips without the golden set or
// the weights.
#include "nanoinfer/model/qwen2.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <optional>
#include <stdexcept>

#include "kernels/support.h"
#include "nanoinfer/model/device_weights.h"
#include "support/real_model.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::model::Qwen2;

class Qwen2Golden : public GoldenKernel {
 protected:
  void SetUp() override {
    GoldenKernel::SetUp();
    if (IsSkipped()) return;
    const auto dir = real_model_dir(index());
    if (!dir) GTEST_SKIP() << "weights not in the HF cache; set EDGEEXIT_MODEL_DIR";
    model_.emplace(nanoinfer::model::load_qwen2(*dir), /*capacity=*/256);
  }

  struct Output {
    std::vector<Bf16> hidden;
    std::vector<float> logits;
  };

  // Feeds `ids` from position 0, `step` tokens per call, and collects every position's output.
  Output run(const std::vector<std::int32_t>& ids, int step) {
    Output out;
    const int n = static_cast<int>(ids.size());
    for (int first = 0; first < n; first += step) {
      const int rows = std::min(step, n - first);
      model_->forward(std::span(ids).subspan(first, rows), first);
      append(out.hidden, model_->hidden(), std::size_t(rows) * model_->config().hidden_size);
      append(out.logits, model_->logits(0, rows), std::size_t(rows) * model_->config().vocab_size);
    }
    return out;
  }

  std::optional<Qwen2> model_;

 private:
  template <typename T>
  static void append(std::vector<T>& host, const T* device, std::size_t n) {
    host.resize(host.size() + n);
    cuda_ok(
        cudaMemcpy(host.data() + host.size() - n, device, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

TEST_F(Qwen2Golden, T2LogitsAndHiddenStatesWithinTolerance) {
  for (const std::string name : {"model/plain", "model/chat_math", "model/chat_long"}) {
    SCOPED_TRACE(name);
    const Output out = run(i32(load(name + "/ids")), kMaxRows);
    expect_close(load(name + "/hidden"), out.hidden);
    expect_close(load(name + "/logits"), out.logits);
  }
}

// SPEC §4.4: prefill in chunks gives the bits of decoding one token at a time.
TEST_F(Qwen2Golden, PrefillIsBitwiseIdenticalToDecode) {
  const auto ids = i32(load("model/chat_math/ids"));
  const Output decode = run(ids, 1);
  for (const int step : {5, kMaxRows}) {
    SCOPED_TRACE(step);
    const Output prefill = run(ids, step);
    EXPECT_TRUE(same_bits(prefill.hidden, decode.hidden));
    EXPECT_TRUE(same_bits(prefill.logits, decode.logits));
  }
}

TEST_F(Qwen2Golden, RefusesTokensAndPositionsItCannotTake) {
  const std::vector<std::int32_t> one = {1}, many(kMaxRows + 1, 1);
  EXPECT_THROW(model_->forward({}, 0), std::invalid_argument);
  EXPECT_THROW(model_->forward(many, 0), std::invalid_argument);
  EXPECT_THROW(model_->forward(one, -1), std::invalid_argument);
  EXPECT_THROW(model_->forward(one, 256), std::invalid_argument);  // Past the capacity.
  EXPECT_THROW(model_->forward(std::vector<std::int32_t>{-1}, 0), std::invalid_argument);
  EXPECT_THROW(model_->forward(std::vector<std::int32_t>{151936}, 0), std::invalid_argument);
  model_->forward(one, 0);
  EXPECT_THROW((void)model_->logits(0, 2), std::invalid_argument);  // Only one row was run.
}

}  // namespace
