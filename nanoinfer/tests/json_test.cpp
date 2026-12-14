#include "nanoinfer/io/json.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

using nanoinfer::io::JsonDocument;
using nanoinfer::io::JsonError;
using nanoinfer::io::JsonWriter;

// Expects `fn` to throw JsonError whose message contains `needle`.
template <class Fn>
void expect_json_error(Fn fn, const std::string& needle) {
  try {
    fn();
    FAIL() << "expected JsonError containing '" << needle << "'";
  } catch (const JsonError& e) {
    EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
  }
}

TEST(Json, ReadsEveryValueType) {
  auto doc = JsonDocument::parse(
      R"({"n": null, "t": true, "i": -7, "u": 18446744073709551615, "d": 1.5, "s": "héllo",
          "a": [1, 2, 3], "o": {"k": "v"}})");
  auto r = doc.root();
  EXPECT_TRUE(r.at("n").is_null());
  EXPECT_TRUE(r.at("t").as_bool());
  EXPECT_EQ(r.at("i").as_int64(), -7);
  EXPECT_EQ(r.at("u").as_uint64(), std::numeric_limits<std::uint64_t>::max());
  EXPECT_DOUBLE_EQ(r.at("d").as_double(), 1.5);
  EXPECT_EQ(r.at("s").as_string(), "héllo");
  ASSERT_EQ(r.at("a").size(), 3u);
  EXPECT_EQ(r.at("a")[2].as_int64(), 3);
  EXPECT_EQ(r.at("o").at("k").as_string(), "v");
  EXPECT_DOUBLE_EQ(r.at("i").as_double(), -7.0);  // An integer is also a number.
}

TEST(Json, MembersKeepFileOrder) {
  auto doc = JsonDocument::parse(R"({"b": 1, "a": 2, "c": 3})");
  std::vector<std::string> keys;
  for (const auto& [k, v] : doc.root().members()) keys.emplace_back(k);
  EXPECT_EQ(keys, (std::vector<std::string>{"b", "a", "c"}));
}

TEST(Json, FindReturnsNulloptForAMissingKey) {
  auto doc = JsonDocument::parse(R"({"a": 1})");
  EXPECT_FALSE(doc.root().find("b").has_value());
  EXPECT_TRUE(doc.root().contains("a"));
}

TEST(Json, ErrorsNameThePath) {
  auto doc = JsonDocument::parse(R"({"layers": [{"name": 3}]})");
  auto r = doc.root();
  expect_json_error([&] { (void)r.at("layers")[0].at("name").as_string(); }, "$.layers[0].name");
  expect_json_error([&] { (void)r.at("missing"); }, "missing");
  expect_json_error([&] { (void)r.at("layers")[5]; }, "$.layers");
}

TEST(Json, IntegerAccessorsRefuseFractionsAndOverflow) {
  auto doc = JsonDocument::parse(R"({"f": 1.0, "big": 18446744073709551615, "neg": -1})");
  auto r = doc.root();
  EXPECT_FALSE(r.at("f").is_integer());
  expect_json_error([&] { (void)r.at("f").as_int64(); }, "$.f");
  expect_json_error([&] { (void)r.at("big").as_int64(); }, "$.big");
  expect_json_error([&] { (void)r.at("neg").as_uint64(); }, "$.neg");
}

TEST(Json, RefusesDuplicateKeysAtAnyDepth) {
  expect_json_error([] { JsonDocument::parse(R"({"a": 1, "a": 2})"); }, "duplicate key 'a'");
  expect_json_error([] { JsonDocument::parse(R"({"x": [{"k": 1, "k": 1}]})"); }, "$.x[0]");
}

TEST(Json, RefusesNanTrailingDataAndEmptyInput) {
  expect_json_error([] { JsonDocument::parse(R"({"a": NaN})"); }, "position");
  expect_json_error([] { JsonDocument::parse(R"({"a": 1} x)"); }, "position");
  expect_json_error([] { JsonDocument::parse(""); }, "empty");
}

TEST(Json, ReadFileNamesTheFile) {
  const auto dir = std::filesystem::path(::testing::TempDir()) / "json_test";
  std::filesystem::create_directories(dir);
  const auto good = dir / "good.json";
  std::ofstream(good) << R"({"a": [1, 2]})";
  EXPECT_EQ(JsonDocument::read_file(good).root().at("a").size(), 2u);

  const auto bad = dir / "bad.json";
  std::ofstream(bad) << "{";
  expect_json_error([&] { JsonDocument::read_file(bad); }, "bad.json");
  expect_json_error([&] { JsonDocument::read_file(dir / "absent.json"); }, "absent.json");
}

TEST(JsonWriter, WritesCompactJsonThatReadsBack) {
  const std::vector<std::int32_t> ids = {151646, -1, 0};
  JsonWriter w;
  w.begin_object()
      .key("query_id")
      .value(std::uint32_t{7})
      .key("ids")
      .array(ids)
      .key("name")
      .value("a\"b\n")
      .key("ok")
      .value(true)
      .key("none")
      .null()
      .key("nested")
      .begin_array()
      .begin_object()
      .end_object()
      .end_array()
      .end_object();
  const std::string text = w.finish();
  EXPECT_EQ(text.find('\n'), std::string::npos);  // One line, for JSONL.
  EXPECT_EQ(text, R"({"query_id":7,"ids":[151646,-1,0],"name":"a\"b\n","ok":true,"none":null,)"
                  R"("nested":[{}]})");
}

TEST(JsonWriter, FloatsRoundTripBitExactly) {
  const std::vector<float> fs = {0.1f, -3.4028235e38f, 1.0e-45f, 0.0f, 2.5f};
  const double d = 0.1 + 0.2;
  JsonWriter w;
  w.begin_object().key("f").array(fs).key("d").value(d).end_object();
  auto doc = JsonDocument::parse(w.finish());
  auto f = doc.root().at("f");
  for (std::size_t i = 0; i < fs.size(); ++i) {
    EXPECT_EQ(static_cast<float>(f[i].as_double()), fs[i]) << i;
  }
  EXPECT_EQ(doc.root().at("d").as_double(), d);
  // A float is written in its own shortest form, not as the double it widens to.
  EXPECT_NE(w.finish().find("0.1,"), std::string::npos) << w.finish();
}

TEST(JsonWriter, RefusesNonFiniteNumbers) {
  JsonWriter w;
  w.begin_array().value(std::numeric_limits<double>::quiet_NaN()).end_array();
  expect_json_error([&] { (void)w.finish(); }, "");
}

TEST(JsonWriter, RefusesMisuse) {
  expect_json_error([] { JsonWriter().begin_object().value(1.0); }, "key");
  expect_json_error([] { JsonWriter().begin_array().key("k"); }, "key");
  expect_json_error([] { JsonWriter().begin_object().end_array(); }, "end_array");
  expect_json_error([] { JsonWriter().value(true).value(false); }, "second");
  expect_json_error([] { (void)JsonWriter().begin_object().finish(); }, "unclosed");
  expect_json_error([] { (void)JsonWriter().finish(); }, "nothing");
  expect_json_error([] { JsonWriter().begin_object().key("a").key("b"); }, "key");
  expect_json_error([] { JsonWriter().begin_object().key("a").null().key("a"); },
                    "duplicate key 'a'");
  // The same key in two different objects is fine.
  EXPECT_NO_THROW(JsonWriter()
                      .begin_array()
                      .begin_object()
                      .key("a")
                      .null()
                      .end_object()
                      .begin_object()
                      .key("a")
                      .null()
                      .end_object()
                      .end_array());
}

TEST(JsonWriter, PrettyOutputReadsBack) {
  JsonWriter w;
  w.begin_object().key("a").value(std::int64_t{1}).end_object();
  const std::string text = w.finish(/*pretty=*/true);
  EXPECT_NE(text.find('\n'), std::string::npos);
  EXPECT_EQ(JsonDocument::parse(text).root().at("a").as_int64(), 1);
}

}  // namespace
