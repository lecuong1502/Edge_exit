// Reads real golden files from `python -m edgeexit.oracle` (docs/SPEC.md §6.8) and checks two
// op cases against a plain CPU reference. Skipped when the golden set is absent, as on CI.
// Set EDGEEXIT_DATA_DIR to read another data/ directory.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "nanoinfer/testing/golden.h"

namespace {

namespace fs = std::filesystem;
using nanoinfer::testing::check_close;
using nanoinfer::testing::GoldenTensor;
using nanoinfer::testing::read_golden;

fs::path golden_dir() {
  const char* env = std::getenv("EDGEEXIT_DATA_DIR");
  const fs::path data = env != nullptr && *env != '\0' ? env : EDGEEXIT_DEFAULT_DATA_DIR;
  return data / "golden" / "deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B";
}

class GoldenModel : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!fs::exists(golden_dir() / "index.json")) {
      GTEST_SKIP() << "no golden set at " << golden_dir()
                   << "; run: uv run --group ml python -m edgeexit.oracle";
    }
  }
  static GoldenTensor load(const fs::path& rel) { return read_golden(golden_dir() / rel); }
};

// y[i] = W @ x[i] for W of shape [out, in], accumulating in double.
std::vector<float> matvec_rows(const std::vector<float>& w, std::int64_t out, std::int64_t in,
                               const std::vector<float>& x, std::int64_t rows) {
  std::vector<float> y(static_cast<std::size_t>(rows * out));
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t o = 0; o < out; ++o) {
      double acc = 0.0;
      for (std::int64_t i = 0; i < in; ++i) acc += double{w[o * in + i]} * x[r * in + i];
      y[r * out + o] = static_cast<float>(acc);
    }
  }
  return y;
}

TEST_F(GoldenModel, EmbeddingIsAnExactGather) {
  auto ids = load("embedding/ids.bin").to_int64();
  auto table = load("params/model.embed_tokens.weight.bin");
  auto expected = load("embedding/y.bin");
  ASSERT_EQ(table.shape.size(), 2u);
  const std::int64_t hidden = table.shape[1];
  auto rows = table.to_float();
  std::vector<float> actual;
  for (std::int64_t id : ids) {
    actual.insert(actual.end(), rows.begin() + id * hidden, rows.begin() + (id + 1) * hidden);
  }
  EXPECT_EQ(expected.atol, 0.0);
  auto r = check_close(expected, actual);
  EXPECT_TRUE(r.ok) << r.num_bad << " mismatches, first at " << r.first_bad_index;
}

TEST_F(GoldenModel, MlpWithinTolerance) {
  auto x = load("mlp/x.bin");
  auto gate = load("params/model.layers.0.mlp.gate_proj.weight.bin");
  auto up = load("params/model.layers.0.mlp.up_proj.weight.bin");
  auto down = load("params/model.layers.0.mlp.down_proj.weight.bin");
  auto expected = load("mlp/y.bin");
  const std::int64_t rows = x.shape[0], hidden = x.shape[1], inter = gate.shape[0];

  auto xs = x.to_float();
  auto g = matvec_rows(gate.to_float(), inter, hidden, xs, rows);
  auto u = matvec_rows(up.to_float(), inter, hidden, xs, rows);
  for (std::size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
  auto actual = matvec_rows(down.to_float(), hidden, inter, g, rows);

  EXPECT_GT(expected.atol, 0.0);
  auto r = check_close(expected, actual);
  EXPECT_TRUE(r.ok) << r.num_bad << " mismatches, max abs err " << r.max_abs_err << " vs atol "
                    << expected.atol;
}

}  // namespace
