// Tests for the golden tensor reader against the fixture written by edgeexit.oracle.golden
// (docs/SPEC.md §6.8). tests/oracle/test_cpp_fixture.py keeps the fixture in sync with the
// Python writer, so these tests pin the format from both sides.
#include "nanoinfer/testing/golden.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using nanoinfer::testing::GoldenDtype;
using nanoinfer::testing::GoldenFormatError;
using nanoinfer::testing::GoldenRole;
using nanoinfer::testing::read_golden;

const fs::path kFixtures = EDGEEXIT_GOLDEN_FIXTURE_DIR;

std::vector<char> slurp(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

fs::path write_temp(const std::string& name, const std::vector<char>& bytes) {
  fs::path p = fs::path(::testing::TempDir()) / name;
  std::ofstream(p, std::ios::binary)
      .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  return p;
}

TEST(ReadGolden, F32ExpectedWithTolerances) {
  auto t = read_golden(kFixtures / "f32_expected.bin");
  EXPECT_EQ(t.dtype, GoldenDtype::kF32);
  EXPECT_EQ(t.role, GoldenRole::kExpected);
  EXPECT_EQ(t.shape, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(t.numel(), 6);
  EXPECT_DOUBLE_EQ(t.atol, 0.5);
  EXPECT_DOUBLE_EQ(t.rtol, 0.25);
  EXPECT_DOUBLE_EQ(t.mean_atol, 0.375);
  EXPECT_EQ(t.to_float(), (std::vector<float>{1.0f, -2.0f, 0.5f, 3.25f, 0.0f, -0.125f}));
}

TEST(ReadGolden, Bf16ParamWidensExactly) {
  auto t = read_golden(kFixtures / "bf16_param.bin");
  EXPECT_EQ(t.dtype, GoldenDtype::kBF16);
  EXPECT_EQ(t.role, GoldenRole::kParam);
  auto v = t.to_float();
  ASSERT_EQ(v.size(), 4u);
  EXPECT_EQ(v[0], 1.0f);
  EXPECT_EQ(v[1], -2.5f);
  EXPECT_EQ(v[2], 0.0f);
  EXPECT_EQ(v[3], std::numeric_limits<float>::infinity());
  EXPECT_EQ(t.bytes.size(), 8u);  // raw BF16 bits stay available for upload
}

TEST(ReadGolden, IntegerInputs) {
  EXPECT_EQ(read_golden(kFixtures / "i32_input.bin").to_int64(),
            (std::vector<int64_t>{0, -1, 151935}));
  EXPECT_EQ(read_golden(kFixtures / "i64_input.bin").to_int64(),
            (std::vector<int64_t>{int64_t{1} << 40, -3}));
}

TEST(ReadGolden, ScalarHasNoDims) {
  auto t = read_golden(kFixtures / "f32_scalar.bin");
  EXPECT_TRUE(t.shape.empty());
  EXPECT_EQ(t.numel(), 1);
  EXPECT_EQ(t.to_float(), (std::vector<float>{3.25f}));
}

TEST(ReadGolden, WrongConversionThrows) {
  EXPECT_THROW(read_golden(kFixtures / "i32_input.bin").to_float(), GoldenFormatError);
  EXPECT_THROW(read_golden(kFixtures / "f32_scalar.bin").to_int64(), GoldenFormatError);
}

TEST(ReadGolden, RejectsCorruptFiles) {
  auto good = slurp(kFixtures / "f32_expected.bin");

  auto bad_magic = good;
  bad_magic[0] = 'X';
  EXPECT_THROW(read_golden(write_temp("bad_magic.bin", bad_magic)), GoldenFormatError);

  auto bad_version = good;
  bad_version[4] = 2;
  EXPECT_THROW(read_golden(write_temp("bad_version.bin", bad_version)), GoldenFormatError);

  auto bad_dtype = good;
  bad_dtype[8] = 99;
  EXPECT_THROW(read_golden(write_temp("bad_dtype.bin", bad_dtype)), GoldenFormatError);

  auto truncated = good;
  truncated.pop_back();
  EXPECT_THROW(read_golden(write_temp("truncated.bin", truncated)), GoldenFormatError);

  auto padded = good;
  padded.push_back(0);
  EXPECT_THROW(read_golden(write_temp("padded.bin", padded)), GoldenFormatError);

  std::vector<char> short_header(good.begin(), good.begin() + 10);
  EXPECT_THROW(read_golden(write_temp("short.bin", short_header)), GoldenFormatError);

  EXPECT_THROW(read_golden(kFixtures / "does_not_exist.bin"), GoldenFormatError);
}

TEST(CheckClose, AppliesAtolPlusRtolTimesExpected) {
  // atol 0.5, rtol 0.25, mean_atol 0.375
  auto expected = read_golden(kFixtures / "f32_expected.bin");
  // Bound per element: 0.5 + 0.25 * |e|, so for e = 3.25 the bound is 1.3125.
  std::vector<float> actual = {1.0f, -2.0f, 0.5f, 3.25f + 1.3f, 0.0f, -0.125f};
  auto ok = nanoinfer::testing::check_close(expected, actual);
  EXPECT_TRUE(ok.ok);
  EXPECT_NEAR(ok.max_abs_err, 1.3, 1e-6);

  actual[3] = 3.25f + 1.4f;
  auto bad = nanoinfer::testing::check_close(expected, actual);
  EXPECT_FALSE(bad.ok);
  EXPECT_EQ(bad.num_bad, 1);
  EXPECT_EQ(bad.first_bad_index, 3);
  EXPECT_TRUE(bad.mean_ok);  // 1.4 / 6 elements is within mean_atol
}

TEST(CheckClose, MeanErrorBoundCatchesSystematicDrift) {
  auto expected = read_golden(kFixtures / "f32_expected.bin");
  auto actual = expected.to_float();
  for (float& v : actual) v += 0.45f;  // each element is within atol, but the mean is not
  auto r = nanoinfer::testing::check_close(expected, actual);
  EXPECT_EQ(r.num_bad, 0);
  EXPECT_FALSE(r.mean_ok);
  EXPECT_FALSE(r.ok);
  EXPECT_NEAR(r.mean_abs_err, 0.45, 1e-6);
}

TEST(CheckClose, NanNeverMatchesAndSizeMismatchThrows) {
  auto expected = read_golden(kFixtures / "f32_expected.bin");
  std::vector<float> actual = {std::nanf(""), -2.0f, 0.5f, 3.25f, 0.0f, -0.125f};
  EXPECT_FALSE(nanoinfer::testing::check_close(expected, actual).ok);
  EXPECT_THROW(nanoinfer::testing::check_close(expected, std::vector<float>(5)), GoldenFormatError);
  auto input = read_golden(kFixtures / "i32_input.bin");
  EXPECT_THROW(nanoinfer::testing::check_close(input, std::vector<float>(3)), GoldenFormatError);
}

}  // namespace
