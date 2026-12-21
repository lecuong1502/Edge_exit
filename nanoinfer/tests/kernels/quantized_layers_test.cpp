// T1 (docs/SPEC.md §9) on layers of the real R1-Distill-Qwen-1.5B quantized models (label "gpu").
// Skips without the golden set or the model.
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <string>

#include "kernels/support.h"
#include "nanoinfer/io/safetensors.h"
#include "nanoinfer/kernels/linear.h"
#include "nanoinfer/kernels/mlp.h"
#include "nanoinfer/model/qwen2_weights.h"
#include "support/pack_bits.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::AnyLinear;
using nanoinfer::kernels::to_float;
using nanoinfer::kernels::W3Linear;
using nanoinfer::kernels::W4Group;
using nanoinfer::kernels::W4Linear;

constexpr int kGroupSize = 128;

// T1 on the layers of the real quantized models, in the layout load_qwen2() uploads.
class QuantizedLayers : public GoldenKernel, public ::testing::WithParamInterface<const char*> {
 protected:
  void SetUp() override {
    open_golden(GetParam());
    if (IsSkipped()) return;
    const auto dir = quantized_model_dir(index());
    if (!dir) GTEST_SKIP() << "no " << GetParam() << " model; see support/real_model.h";
    files_.emplace(nanoinfer::io::WeightSet::open(*dir));
  }

  bool w3() const { return std::string(GetParam()) == "w3"; }

  // Layer 0's `name`, such as "mlp.up_proj", on the device.
  struct Layer {
    DeviceBuffer<std::uint32_t> words;
    std::optional<DeviceBuffer<W4Group>> groups;  // W4
    std::optional<DeviceBuffer<Bf16>> scales;     // W3
    std::optional<DeviceBuffer<Bf16>> bias;
    int in, out;
    AnyLinear linear() const {
      const Bf16* b = bias ? bias->get() : nullptr;
      if (groups) {
        return W4Linear{
            .weight = words.get(), .groups = groups->get(), .bias = b, .in = in, .out = out};
      }
      return W3Linear{
          .weight = words.get(), .scales = scales->get(), .bias = b, .in = in, .out = out};
    }
  };
  template <typename T>
  std::vector<T> read(const std::string& name) const {
    const auto& t = files_->at(name);
    std::vector<T> v(t.data.size() / sizeof(T));
    std::memcpy(v.data(), t.data.data(), t.data.size());
    return v;
  }
  std::unique_ptr<Layer> upload(const std::string& name) const {
    const std::string layer = "model.layers.0." + name;
    const auto& shape = files_->at(layer + ".weight_scale").shape;
    auto l = std::unique_ptr<Layer>(
        new Layer{DeviceBuffer<std::uint32_t>(read<std::uint32_t>(layer + ".weight_packed")),
                  std::nullopt, std::nullopt, std::nullopt, static_cast<int>(shape[1]) * kGroupSize,
                  static_cast<int>(shape[0])});
    if (w3()) {
      l->scales.emplace(read<Bf16>(layer + ".weight_scale"));
    } else {
      l->groups.emplace(nanoinfer::model::w4_groups(*files_, layer));
    }
    if (files_->find(layer + ".bias") != nullptr) {
      l->bias.emplace(bf16(load("params/" + layer + ".bias")));
    }
    return l;
  }

  std::optional<nanoinfer::io::WeightSet> files_;
};

// The oracle dequantizes the model's file on its own (edgeexit/oracle/quantized.py), exactly.
TEST_P(QuantizedLayers, TheLayoutHoldsTheOraclesWeightsExactly) {
  for (const std::string name :
       {"self_attn.q_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
    SCOPED_TRACE(name);
    const std::string layer = "model.layers.0." + name;
    const std::vector<float> want = load("params/" + layer + ".weight").to_float();
    const auto& shape = files_->at(layer + ".weight_scale").shape;
    const std::size_t out = shape[0], in = shape[1] * kGroupSize;
    ASSERT_EQ(want.size(), out * in);
    std::vector<W4Group> groups;
    if (w3()) {
      for (const Bf16 scale : read<Bf16>(layer + ".weight_scale")) groups.push_back({scale, 0});
    } else {
      groups = nanoinfer::model::w4_groups(*files_, layer);
    }
    const auto q =
        unpack_rows(read<std::uint32_t>(layer + ".weight_packed"), out, in, w3() ? 3 : 4);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const W4Group g = groups[i / kGroupSize];
      bad += static_cast<float>(q[i] - g.zero) * to_float(g.scale) != want[i];
    }
    EXPECT_EQ(bad, 0u);
  }
}

TEST_P(QuantizedLayers, T1QProjWithinTolerance) {
  const auto layer = upload("self_attn.q_proj");
  const std::vector<Bf16> x = bf16(load("q_proj/x"));
  const DeviceBuffer<Bf16> d_x(x);
  const int rows = static_cast<int>(x.size()) / layer->in;
  DeviceBuffer<Bf16> y(static_cast<std::size_t>(rows) * layer->out);
  gemv(layer->linear(), d_x.get(), rows, y.get(), nullptr);
  const auto want = load("q_proj/y");
  expect_close(want, y.host());

  // The golden tolerance allows for weights rounded to BF16. This kernel rounds none, so against
  // the FP32 reference only its sums' order and the final rounding to BF16 remain.
  const std::vector<float> got = to_floats(y.host()), reference = want.to_float();
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], reference[i], std::abs(reference[i]) / 256 + 2e-3) << i;
  }
}

TEST_P(QuantizedLayers, T1MlpWithinTolerance) {
  const auto gate = upload("mlp.gate_proj"), up = upload("mlp.up_proj"),
             down = upload("mlp.down_proj");
  const nanoinfer::kernels::MlpWeights w{
      .gate = gate->linear(), .up = up->linear(), .down = down->linear()};
  const std::vector<Bf16> x = bf16(load("mlp/x"));
  const int rows = static_cast<int>(x.size()) / gate->in;
  const DeviceBuffer<Bf16> d_x(x);
  DeviceBuffer<Bf16> scratch(mlp_scratch_size(w, rows)), y(x.size());
  mlp(w, d_x.get(), rows, scratch.get(), y.get(), nullptr);
  expect_close(load("mlp/y"), y.host());
}

INSTANTIATE_TEST_SUITE_P(R1Distill, QuantizedLayers, ::testing::Values("w4-awq", "w4-gptq", "w3"),
                         precision_name);

}  // namespace
