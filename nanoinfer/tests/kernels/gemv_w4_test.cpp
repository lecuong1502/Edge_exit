#include "nanoinfer/kernels/gemv_w4.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

#include "kernels/support.h"
#include "nanoinfer/io/safetensors.h"
#include "nanoinfer/kernels/mlp.h"
#include "nanoinfer/model/qwen2_weights.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::gemv;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::kernels::kW4GroupSize;
using nanoinfer::kernels::kW4InputsPerWord;
using nanoinfer::kernels::to_bf16;
using nanoinfer::kernels::to_float;
using nanoinfer::kernels::W4Group;
using nanoinfer::kernels::W4Linear;

// A random W4 matrix, with its integers kept unpacked for reference sums.
struct Matrix {
  int in, out;
  std::vector<int> q;                // [out, in], in [-8, 7]
  std::vector<std::uint32_t> words;  // q, packed
  std::vector<W4Group> groups;

  // Scales are 2^-3 to 2^0 when `exact`, else random BF16 values.
  Matrix(int in, int out, unsigned seed, bool exact)
      : in(in), out(out), q(std::size_t(in) * out), words(q.size() / kW4InputsPerWord) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> integer(-8, 7), shift(0, 3);
    std::uniform_real_distribution<float> scale(0.001f, 0.1f);
    for (std::size_t i = 0; i < q.size(); ++i) {
      q[i] = integer(gen);
      words[i / kW4InputsPerWord] |= static_cast<std::uint32_t>(q[i] + 8)
                                     << (4 * (i % kW4InputsPerWord));
    }
    for (int g = 0; g < out * (in / kW4GroupSize); ++g) {
      groups.push_back({to_bf16(exact ? std::ldexp(1.0f, -shift(gen)) : scale(gen)),
                        static_cast<std::int16_t>(integer(gen))});
    }
  }
};

std::vector<Bf16> run(const Matrix& m, const Bf16* bias, const std::vector<Bf16>& x) {
  const int rows = static_cast<int>(x.size()) / m.in;
  const DeviceBuffer<std::uint32_t> words(m.words);
  const DeviceBuffer<W4Group> groups(m.groups);
  const DeviceBuffer<Bf16> d_x(x);
  DeviceBuffer<Bf16> y(static_cast<std::size_t>(rows) * m.out);
  gemv(
      W4Linear{
          .weight = words.get(), .groups = groups.get(), .bias = bias, .in = m.in, .out = m.out},
      d_x.get(), rows, y.get(), nullptr);
  return y.host();
}

// Small integers times power-of-two scales: every step of the kernel is exact, so its output must
// be the true sum, rounded once.
TEST(GemvW4, GivesTheExactSumRoundedOnceWhenNothingElseRounds) {
  std::mt19937 gen(3);
  std::uniform_int_distribution<int> integer(-8, 8);
  for (const int in : {128, 384, 1536, 8960}) {  // Fewer chunks than lanes; ragged; full passes.
    SCOPED_TRACE(in);
    constexpr int kOut = 37, kRows = 3;
    const Matrix m(in, kOut, 20, /*exact=*/true);
    std::vector<Bf16> x, b;
    for (int i = 0; i < kRows * in; ++i) x.push_back(to_bf16(static_cast<float>(integer(gen))));
    for (int o = 0; o < kOut; ++o) b.push_back(to_bf16(static_cast<float>(integer(gen))));
    const DeviceBuffer<Bf16> d_b(b);
    std::vector<Bf16> want;
    for (int r = 0; r < kRows; ++r) {
      for (int o = 0; o < kOut; ++o) {
        double sum = to_float(b[o]);
        for (int i = 0; i < in; ++i) {
          const W4Group g = m.groups[o * (in / kW4GroupSize) + i / kW4GroupSize];
          sum += double(m.q[o * in + i] - g.zero) * to_float(g.scale) * to_float(x[r * in + i]);
        }
        want.push_back(to_bf16(static_cast<float>(sum)));
      }
    }
    EXPECT_TRUE(same_bits(run(m, d_b.get(), x), want));
  }
}

TEST(GemvW4, WithoutABiasAddsNothing) {
  const Matrix m(256, 40, 21, /*exact=*/false);
  const auto x = random_bf16(256 * 2, 22);
  const DeviceBuffer<Bf16> zero(std::vector<Bf16>(40, Bf16{0}));
  EXPECT_TRUE(same_bits(run(m, nullptr, x), run(m, zero.get(), x)));
}

// ADR-0003: whatever the number of rows, and wherever a row sits among them, its bits match.
TEST(GemvW4, ARowIsBitwiseIdenticalAtEveryBatchSize) {
  constexpr int kIn = 1536, kOut = 515;
  const Matrix m(kIn, kOut, 23, /*exact=*/false);
  const DeviceBuffer<Bf16> b(random_bf16(kOut, 24));
  const auto x = random_bf16(kMaxRows * kIn, 25);
  std::vector<Bf16> alone;
  for (int r = 0; r < kMaxRows; ++r) {
    const auto y = run(m, b.get(), slice(x, r * kIn, kIn));
    alone.insert(alone.end(), y.begin(), y.end());
  }
  for (int rows = 2; rows <= kMaxRows; ++rows) {
    const int first = kMaxRows - rows;  // So each row also moves within the batch.
    EXPECT_TRUE(same_bits(run(m, b.get(), slice(x, first * kIn, rows * kIn)),
                          slice(alone, first * kOut, rows * kOut)))
        << rows << " rows";
  }
}

TEST(GemvW4, ANanInputGivesANanRowAndLeavesTheOthers) {
  const Matrix m(128, 33, 26, /*exact=*/false);
  auto x = random_bf16(128 * 2, 27);
  const auto clean = run(m, nullptr, x);
  x[128 + 77] = Bf16{nanoinfer::kernels::kBf16NanBits};
  const auto y = run(m, nullptr, x);
  EXPECT_TRUE(same_bits(slice(y, 0, 33), slice(clean, 0, 33)));
  for (int o = 0; o < 33; ++o) EXPECT_TRUE(std::isnan(to_float(y[33 + o]))) << o;
}

// T1 on the layers of the real quantized models, in the layout load_qwen2() uploads.
class W4Golden : public GoldenKernel, public ::testing::WithParamInterface<const char*> {
 protected:
  void SetUp() override {
    open_golden(GetParam());
    if (IsSkipped()) return;
    const auto dir = quantized_model_dir(index());
    if (!dir) GTEST_SKIP() << "no " << GetParam() << " model; see support/real_model.h";
    files_.emplace(nanoinfer::io::WeightSet::open(*dir));
  }

  // Layer 0's `name`, such as "mlp.up_proj", on the device.
  struct Layer {
    DeviceBuffer<std::uint32_t> words;
    DeviceBuffer<W4Group> groups;
    std::optional<DeviceBuffer<Bf16>> bias;
    int in, out;
    W4Linear linear() const {
      return {.weight = words.get(),
              .groups = groups.get(),
              .bias = bias ? bias->get() : nullptr,
              .in = in,
              .out = out};
    }
  };
  std::vector<std::uint32_t> words(const std::string& layer) const {
    const auto& t = files_->at(layer + ".weight_packed");
    std::vector<std::uint32_t> v(t.data.size() / 4);
    std::memcpy(v.data(), t.data.data(), t.data.size());
    return v;
  }
  std::unique_ptr<Layer> upload(const std::string& name) const {
    const std::string layer = "model.layers.0." + name;
    const auto& shape = files_->at(layer + ".weight_packed").shape;
    auto l = std::unique_ptr<Layer>(
        new Layer{DeviceBuffer<std::uint32_t>(words(layer)),
                  DeviceBuffer<W4Group>(nanoinfer::model::w4_groups(*files_, layer)), std::nullopt,
                  static_cast<int>(shape[1]) * 8, static_cast<int>(shape[0])});
    if (files_->find(layer + ".bias") != nullptr) {
      l->bias.emplace(bf16(load("params/" + layer + ".bias")));
    }
    return l;
  }

  std::optional<nanoinfer::io::WeightSet> files_;
};

// The oracle dequantizes the model's file on its own (edgeexit/oracle/quantized.py), exactly.
TEST_P(W4Golden, TheLayoutHoldsTheOraclesWeightsExactly) {
  for (const std::string name :
       {"self_attn.q_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
    SCOPED_TRACE(name);
    const std::string layer = "model.layers.0." + name;
    const auto golden = load("params/" + layer + ".weight");
    const std::vector<float> want = golden.to_float();
    const auto packed = words(layer);
    const auto groups = nanoinfer::model::w4_groups(*files_, layer);
    ASSERT_EQ(packed.size() * kW4InputsPerWord, want.size());
    ASSERT_EQ(groups.size() * kW4GroupSize, want.size());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const int q = static_cast<int>((packed[i / 8] >> (4 * (i % 8))) & 0xFu) - 8;
      const W4Group g = groups[i / kW4GroupSize];
      bad += static_cast<float>(q - g.zero) * to_float(g.scale) != want[i];
    }
    EXPECT_EQ(bad, 0u);
  }
}

TEST_P(W4Golden, T1QProjWithinTolerance) {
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

TEST_P(W4Golden, T1MlpWithinTolerance) {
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

INSTANTIATE_TEST_SUITE_P(R1Distill, W4Golden, ::testing::Values("w4-awq", "w4-gptq"),
                         [](const auto& info) {
                           std::string name = info.param;
                           std::replace(name.begin(), name.end(), '-', '_');
                           return name;
                         });

TEST(GemvW4, RefusesUnsupportedShapes) {
  DeviceBuffer<std::uint32_t> w(64);
  DeviceBuffer<W4Group> g(8);
  DeviceBuffer<Bf16> x(256), y(64);
  auto call = [&](int in, int out, int rows, int offset = 0) {
    gemv(W4Linear{.weight = w.get(), .groups = g.get(), .bias = nullptr, .in = in, .out = out},
         x.get() + offset, rows, y.get(), nullptr);
  };
  EXPECT_THROW(call(64, 1, 1), std::invalid_argument);  // `in` is not a multiple of 128.
  EXPECT_THROW(call(0, 1, 1), std::invalid_argument);
  EXPECT_THROW(call(128, 0, 1), std::invalid_argument);
  EXPECT_THROW(call(128, 1, 0), std::invalid_argument);
  EXPECT_THROW(call(128, 1, kMaxRows + 1), std::invalid_argument);
  EXPECT_THROW(call(128, 1, 1, 1), std::invalid_argument);  // Misaligned x.
}

}  // namespace
