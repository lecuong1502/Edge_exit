#include "nanoinfer/io/safetensors.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "support/safetensors_builder.h"

namespace {

using nanoinfer::io::DType;
using nanoinfer::io::SafetensorsError;
using nanoinfer::io::SafetensorsFile;
using nanoinfer::io::WeightSet;
using nanoinfer::test_support::fresh_dir;
using nanoinfer::test_support::pattern_bytes;
using nanoinfer::test_support::safetensors_bytes;
using nanoinfer::test_support::safetensors_raw;
using nanoinfer::test_support::write_file;

std::span<const std::byte> as_span(const std::string& s) { return std::as_bytes(std::span(s)); }

std::string view_string(std::span<const std::byte> b) {
  return {reinterpret_cast<const char*>(b.data()), b.size()};
}

// Expects parsing `bytes` to fail with a message containing `needle`.
void expect_invalid(const std::string& bytes, const std::string& needle) {
  try {
    (void)SafetensorsFile::parse(as_span(bytes), "test.safetensors");
    FAIL() << "expected an error containing '" << needle << "'";
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find(needle), std::string::npos) << msg;
    EXPECT_NE(msg.find("test.safetensors"), std::string::npos) << msg;
  }
}

std::string header_with(const std::string& entry, std::size_t data_bytes) {
  return safetensors_raw("{" + entry + "}", std::string(data_bytes, '\0'));
}

TEST(DTypes, NamesAndSizesRoundTrip) {
  EXPECT_EQ(nanoinfer::io::parse_dtype("BF16"), DType::kBF16);
  EXPECT_EQ(nanoinfer::io::parse_dtype("F8_E4M3"), DType::kF8E4M3);
  EXPECT_EQ(nanoinfer::io::parse_dtype("bf16"), std::nullopt);
  EXPECT_EQ(nanoinfer::io::dtype_size(DType::kBF16), 2u);
  EXPECT_EQ(nanoinfer::io::dtype_size(DType::kF8E5M2), 1u);
  EXPECT_EQ(nanoinfer::io::dtype_size(DType::kU64), 8u);
  for (auto d : {DType::kBool, DType::kU8, DType::kI8, DType::kF8E5M2, DType::kF8E4M3, DType::kI16,
                 DType::kU16, DType::kF16, DType::kBF16, DType::kI32, DType::kU32, DType::kF32,
                 DType::kF64, DType::kI64, DType::kU64}) {
    EXPECT_EQ(nanoinfer::io::parse_dtype(nanoinfer::io::dtype_name(d)), d);
  }
}

TEST(Safetensors, ReadsTensorsMetadataAndBytes) {
  const std::string a = pattern_bytes(2 * 3 * 2, 1);
  const std::string b = pattern_bytes(4, 2);
  const std::string bytes = safetensors_bytes(
      {{"z.weight", "BF16", {2, 3}, a}, {"a.scale", "F32", {}, b}}, {{"format", "pt"}});
  const auto f = SafetensorsFile::parse(as_span(bytes), "test.safetensors");
  ASSERT_EQ(f.tensors().size(), 2u);
  EXPECT_EQ(f.tensors()[0].name, "a.scale");  // Sorted by name.
  const auto& z = f.at("z.weight");
  EXPECT_EQ(z.dtype, DType::kBF16);
  EXPECT_EQ(z.shape, (std::vector<std::int64_t>{2, 3}));
  EXPECT_EQ(z.numel(), 6);
  EXPECT_EQ(view_string(z.data), a);
  const auto& s = f.at("a.scale");
  EXPECT_TRUE(s.shape.empty());
  EXPECT_EQ(s.numel(), 1);
  EXPECT_EQ(view_string(s.data), b);
  EXPECT_EQ(f.metadata().at("format"), "pt");
  EXPECT_EQ(f.find("missing"), nullptr);
  EXPECT_THROW((void)f.at("missing"), SafetensorsError);
}

TEST(Safetensors, AcceptsEmptyTensorsAndAnEmptyHeader) {
  const std::string bytes = safetensors_bytes({{"e", "F16", {0, 4}, ""}, {"x", "U8", {1}, "q"}});
  const auto f = SafetensorsFile::parse(as_span(bytes), "t");
  EXPECT_EQ(f.at("e").numel(), 0);
  EXPECT_TRUE(f.at("e").data.empty());
  EXPECT_TRUE(SafetensorsFile::parse(as_span(safetensors_raw("{}", "")), "t").tensors().empty());
}

TEST(Safetensors, RefusesTruncatedOrOversizedHeaders) {
  expect_invalid(std::string(5, '\0'), "shorter than 8 bytes");
  std::string huge = safetensors_raw("{}", "");
  huge[0] = '\x00';
  huge[1] = '\x10';  // Claims a 4096-byte header in a 16-byte file.
  expect_invalid(huge, "header length");
  expect_invalid(safetensors_raw("[1, 2]", ""), "JSON object");
  expect_invalid(safetensors_raw("{\"a\": ", ""), "invalid JSON");
}

TEST(Safetensors, RefusesBadTensorEntries) {
  expect_invalid(header_with(R"("t": {"dtype": "F4", "shape": [2], "data_offsets": [0, 1]})", 1),
                 "unknown dtype 'F4'");
  expect_invalid(header_with(R"("t": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 0]})", 0),
                 "$.t.shape[0]");
  expect_invalid(header_with(R"("t": {"dtype": "U8", "shape": [3], "data_offsets": [0, 2]})", 2),
                 "3 elements of U8 need 3 bytes");
  expect_invalid(header_with(R"("t": {"dtype": "U8", "shape": [2], "data_offsets": [1, 0]})", 2),
                 "data_offsets");
  expect_invalid(
      header_with(R"("t": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2], "x": 1})", 2),
      "unknown key 'x'");
  expect_invalid(header_with(R"("t": {"dtype": "U8", "shape": [2]})", 2), "data_offsets");
  expect_invalid(header_with(R"("__metadata__": {"k": 1})", 0), "$.__metadata__.k");
  expect_invalid(header_with(R"("t": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
                                "t": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]})",
                             2),
                 "duplicate key 't'");
}

TEST(Safetensors, RefusesOffsetsThatDoNotTileTheDataSection) {
  const char* a = R"("a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]})";
  expect_invalid(
      header_with(
          std::string(a) + R"(, "b": {"dtype": "U8", "shape": [2], "data_offsets": [1, 3]})", 3),
      "overlap");
  expect_invalid(
      header_with(
          std::string(a) + R"(, "b": {"dtype": "U8", "shape": [2], "data_offsets": [3, 5]})", 5),
      "gap");
  expect_invalid(header_with(a, 3), "trailing");
  expect_invalid(header_with(a, 1), "past the end");
}

TEST(Safetensors, OpenMapsAFileAndNamesItInErrors) {
  const auto dir = fresh_dir("safetensors_open");
  const std::string a = pattern_bytes(8, 3);
  write_file(dir / "w.safetensors", safetensors_bytes({{"w", "F32", {2}, a}}));
  auto f = SafetensorsFile::open(dir / "w.safetensors");
  const std::byte* before = f.at("w").data.data();
  SafetensorsFile moved = std::move(f);
  EXPECT_EQ(moved.at("w").data.data(), before);  // Views survive a move.
  EXPECT_EQ(view_string(moved.at("w").data), a);
  EXPECT_EQ(moved.path(), dir / "w.safetensors");

  write_file(dir / "bad.safetensors", "nope");
  try {
    (void)SafetensorsFile::open(dir / "bad.safetensors");
    FAIL();
  } catch (const SafetensorsError& e) {
    EXPECT_NE(std::string(e.what()).find("bad.safetensors"), std::string::npos) << e.what();
  }
  EXPECT_THROW((void)SafetensorsFile::open(dir / "absent.safetensors"), std::runtime_error);
}

// ---- WeightSet ----

std::string index_json(const std::vector<std::pair<std::string, std::string>>& map) {
  std::string s = R"({"metadata": {"total_size": 0}, "weight_map": {)";
  for (std::size_t i = 0; i < map.size(); ++i) {
    s += (i ? ", " : "") + ("\"" + map[i].first + "\": \"" + map[i].second + "\"");
  }
  return s + "}}";
}

void expect_open_fails(const std::filesystem::path& dir, const std::string& needle) {
  try {
    (void)WeightSet::open(dir);
    FAIL() << "expected an error containing '" << needle << "'";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
  }
}

TEST(WeightSet, OpensASingleFile) {
  const auto dir = fresh_dir("ws_single");
  write_file(dir / "model.safetensors",
             safetensors_bytes({{"b", "U8", {1}, "x"}, {"a", "U8", {1}, "y"}}));
  const auto ws = WeightSet::open(dir);
  EXPECT_EQ(ws.files().size(), 1u);
  EXPECT_EQ(ws.names(), (std::vector<std::string_view>{"a", "b"}));
  EXPECT_EQ(view_string(ws.at("b").data), "x");
  EXPECT_EQ(ws.find("c"), nullptr);
}

TEST(WeightSet, OpensShardsThroughTheIndex) {
  const auto dir = fresh_dir("ws_sharded");
  write_file(dir / "model-00001-of-00002.safetensors",
             safetensors_bytes({{"a", "U8", {1}, "1"}, {"b", "U8", {1}, "2"}}));
  write_file(dir / "model-00002-of-00002.safetensors", safetensors_bytes({{"c", "U8", {1}, "3"}}));
  write_file(dir / "model.safetensors.index.json",
             index_json({{"a", "model-00001-of-00002.safetensors"},
                         {"b", "model-00001-of-00002.safetensors"},
                         {"c", "model-00002-of-00002.safetensors"}}));
  const auto ws = WeightSet::open(dir);
  EXPECT_EQ(ws.files().size(), 2u);
  EXPECT_EQ(ws.names(), (std::vector<std::string_view>{"a", "b", "c"}));
  EXPECT_EQ(view_string(ws.at("c").data), "3");
  const WeightSet moved = std::move(const_cast<WeightSet&>(ws));
  EXPECT_EQ(view_string(moved.at("a").data), "1");  // Lookups survive a move.
}

TEST(WeightSet, RefusesAnIndexThatDisagreesWithItsShards) {
  const auto dir = fresh_dir("ws_mismatch");
  write_file(dir / "s1.safetensors", safetensors_bytes({{"a", "U8", {1}, "1"}}));
  write_file(dir / "s2.safetensors",
             safetensors_bytes({{"b", "U8", {1}, "2"}, {"extra", "U8", {1}, "3"}}));

  write_file(dir / "model.safetensors.index.json",
             index_json({{"a", "s1.safetensors"}, {"b", "s1.safetensors"}}));
  expect_open_fails(dir, "'b'");  // Mapped to s1, which lacks it.

  write_file(dir / "model.safetensors.index.json",
             index_json({{"a", "s1.safetensors"}, {"b", "s2.safetensors"}}));
  expect_open_fails(dir, "'extra'");  // In s2 but not in the index.

  write_file(dir / "model.safetensors.index.json", index_json({{"a", "../s1.safetensors"}}));
  expect_open_fails(dir, "plain file name");
}

TEST(WeightSet, PrefersTheSingleFileAndNeedsOneOfTheTwo) {
  const auto dir = fresh_dir("ws_both");
  expect_open_fails(dir, "model.safetensors");
  write_file(dir / "model.safetensors", safetensors_bytes({{"a", "U8", {1}, "1"}}));
  write_file(dir / "model.safetensors.index.json", "not json");  // Ignored, as in transformers.
  EXPECT_EQ(WeightSet::open(dir).names().size(), 1u);
}

}  // namespace
