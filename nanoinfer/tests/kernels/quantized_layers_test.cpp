// T1 (docs/SPEC.md §9) on layers of the real quantized models of every main-matrix model (label
// "gpu"). Skips what is not on disk.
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
#include "nanoinfer/model/weight_specs.h"
#include "support/pack_bits.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::io::WeightSet;
using nanoinfer::kernels::AnyLinear;
using nanoinfer::kernels::Fp8;
using nanoinfer::kernels::Fp8Linear;
using nanoinfer::kernels::quantizes_input;
using nanoinfer::kernels::to_float;
using nanoinfer::kernels::W3Linear;
using nanoinfer::kernels::W4Group;
using nanoinfer::kernels::W4Linear;

constexpr int kGroupSize = 128;

// A linear layer on the device.
struct Layer {
  DeviceBuffer<std::byte> weight;
  std::optional<DeviceBuffer<W4Group>> groups;  // W4
  std::optional<DeviceBuffer<Bf16>> scales;     // W3 and FP8
  std::optional<DeviceBuffer<Bf16>> bias;
  int in, out;
  AnyLinear linear() const {
    const Bf16* b = bias ? bias->get() : nullptr;
    if (groups) {
      return W4Linear{.weight = reinterpret_cast<const std::uint32_t*>(weight.get()),
                      .groups = groups->get(),
                      .bias = b,
                      .in = in,
                      .out = out};
    }
    if (fp8) {
      return Fp8Linear{.weight = reinterpret_cast<const Fp8*>(weight.get()),
                       .scales = scales->get(),
                       .bias = b,
                       .in = in,
                       .out = out};
    }
    return W3Linear{.weight = reinterpret_cast<const std::uint32_t*>(weight.get()),
                    .scales = scales->get(),
                    .bias = b,
                    .in = in,
                    .out = out};
  }
  bool fp8 = false;
};

template <typename T>
std::vector<T> read(const WeightSet& files, const std::string& name) {
  const auto& t = files.at(name);
  std::vector<T> v(t.data.size() / sizeof(T));
  std::memcpy(v.data(), t.data.data(), t.data.size());
  return v;
}

// `layer`, such as "model.layers.0.mlp.up_proj", in the layout load_model() uploads.
std::unique_ptr<Layer> upload(const WeightSet& files, const std::string& layer,
                              const std::string& precision) {
  const bool fp8 = precision == "fp8";
  const std::string weight = layer + (fp8 ? ".weight" : ".weight_packed");
  const auto& scale = files.at(layer + ".weight_scale").shape;
  const auto in = fp8 ? files.at(weight).shape[1] : scale[1] * kGroupSize;
  auto l = std::unique_ptr<Layer>(new Layer{DeviceBuffer<std::byte>(read<std::byte>(files, weight)),
                                            std::nullopt, std::nullopt, std::nullopt,
                                            static_cast<int>(in), static_cast<int>(scale[0]), fp8});
  if (fp8 || precision == "w3") {
    l->scales.emplace(read<Bf16>(files, layer + ".weight_scale"));
  } else {
    l->groups.emplace(nanoinfer::model::w4_groups(files, layer));
  }
  if (files.find(layer + ".bias") != nullptr) l->bias.emplace(read<Bf16>(files, layer + ".bias"));
  return l;
}

// The layer's output for x, whose input is quantized first if the format says so.
std::vector<Bf16> run(const Layer& layer, const std::vector<Bf16>& x) {
  const AnyLinear a = layer.linear();
  const int rows = static_cast<int>(x.size()) / layer.in;
  DeviceBuffer<Bf16> d_x(x), y(static_cast<std::size_t>(rows) * layer.out);
  if (quantizes_input(a))
    nanoinfer::kernels::fp8_input(d_x.get(), layer.in, rows, d_x.get(), nullptr);
  gemv(a, d_x.get(), rows, y.get(), nullptr);
  return y.host();
}

// T1 on layer 0 of the real quantized models.
class QuantizedLayers : public GoldenKernel, public ::testing::WithParamInterface<ModelCase> {
 protected:
  void SetUp() override {
    open_golden(*GetParam().model, GetParam().precision);
    if (IsSkipped()) return;
    const auto dir = quantized_model_dir(*GetParam().model, index());
    if (!dir) GTEST_SKIP() << "no " << GetParam().precision << " model; see support/real_model.h";
    files_.emplace(WeightSet::open(*dir));
  }

  std::unique_ptr<Layer> layer0(const std::string& name) const {
    return upload(*files_, "model.layers.0." + name, GetParam().precision);
  }

  std::optional<WeightSet> files_;
};

// The oracle dequantizes the model's file on its own (edgeexit/oracle/quantized.py), exactly.
TEST_P(QuantizedLayers, TheLayoutHoldsTheOraclesWeightsExactly) {
  for (const std::string name :
       {"self_attn.q_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
    SCOPED_TRACE(name);
    const std::string layer = "model.layers.0." + name;
    const std::vector<float> want = load("params/" + layer + ".weight").to_float();
    const std::string precision = GetParam().precision;
    const std::vector<Bf16> scale = read<Bf16>(*files_, layer + ".weight_scale");
    const std::size_t out = files_->at(layer + ".weight_scale").shape[0], in = want.size() / out;
    std::vector<float> got;
    if (precision == "fp8") {
      for (const Fp8 w : read<Fp8>(*files_, layer + ".weight")) {
        got.push_back(to_float(w) * to_float(scale[got.size() / in]));
      }
    } else {
      std::vector<W4Group> groups;
      if (precision == "w3") {
        for (const Bf16 v : scale) groups.push_back({v, 0});
      } else {
        groups = nanoinfer::model::w4_groups(*files_, layer);
      }
      ASSERT_EQ(groups.size() * kGroupSize, want.size());
      for (const int q : unpack_rows(read<std::uint32_t>(*files_, layer + ".weight_packed"), out,
                                     in, precision == "w3" ? 3 : 4)) {
        const W4Group g = groups[got.size() / kGroupSize];
        got.push_back(static_cast<float>(q - g.zero) * to_float(g.scale));
      }
    }
    ASSERT_EQ(got.size(), want.size());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
    EXPECT_EQ(bad, 0u);
  }
}

TEST_P(QuantizedLayers, T1QProjWithinTolerance) {
  const std::vector<Bf16> y = run(*layer0("self_attn.q_proj"), bf16(load("q_proj/x")));
  const auto want = load("q_proj/y");
  expect_close(want, y);

  // The golden tolerance allows for weights rounded to BF16. This kernel rounds none, so against
  // the FP32 reference only its sums' order and the final rounding to BF16 remain.
  const std::vector<float> got = to_floats(y), reference = want.to_float();
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], reference[i], std::abs(reference[i]) / 256 + 2e-3) << i;
  }
}

TEST_P(QuantizedLayers, T1MlpWithinTolerance) {
  const auto gate = layer0("mlp.gate_proj"), up = layer0("mlp.up_proj"),
             down = layer0("mlp.down_proj");
  const nanoinfer::kernels::MlpWeights w{
      .gate = gate->linear(), .up = up->linear(), .down = down->linear()};
  const std::vector<Bf16> x = bf16(load("mlp/x"));
  const int rows = static_cast<int>(x.size()) / gate->in;
  const DeviceBuffer<Bf16> d_x(x);
  DeviceBuffer<Bf16> scratch(mlp_scratch_size(w, rows)), y(x.size());
  mlp(w, d_x.get(), rows, scratch.get(), y.get(), nullptr);
  expect_close(load("mlp/y"), y.host());
}

constexpr std::initializer_list<const char*> kPrecisions = {"w4-awq", "w4-gptq", "w3", "fp8"};
INSTANTIATE_TEST_SUITE_P(R1Distill, QuantizedLayers,
                         ::testing::ValuesIn(cases_of(kR1Distill, kPrecisions)), case_name);
INSTANTIATE_TEST_SUITE_P(Nemotron, QuantizedLayers,
                         ::testing::ValuesIn(cases_of(kNemotron, kPrecisions)), case_name);
INSTANTIATE_TEST_SUITE_P(Qwen3, QuantizedLayers, ::testing::ValuesIn(cases_of(kQwen3, kPrecisions)),
                         case_name);

}  // namespace
