#pragma once

// JSON reading and writing for run specs, manifests, configs, and traces (docs/SPEC.md §6).
// A thin C++ layer over the vendored yyjson (third_party/README.md). Never on a measured path.
//
// Reading is strict: the whole input must be one JSON value, NaN and Infinity are refused, and
// an object with a duplicate key is refused (Python keeps the last value, yyjson the first, so
// accepting one would let the two tiers disagree). Every error names the JSON path, such as
// $.layers[3].name, so a bad file can be found without a debugger.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

struct yyjson_doc;
struct yyjson_val;
struct yyjson_mut_doc;
struct yyjson_mut_val;

namespace nanoinfer::io {

class JsonError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// A read-only view of one value inside a JsonDocument. Valid while its document lives.
class JsonValue {
 public:
  bool is_null() const;
  bool is_bool() const;
  bool is_number() const;
  bool is_integer() const;  // A number written without fraction or exponent.
  bool is_string() const;
  bool is_array() const;
  bool is_object() const;

  // Each accessor throws JsonError, naming path(), if the value has another type.
  bool as_bool() const;
  std::int64_t as_int64() const;    // Integers only; refuses values outside int64.
  std::uint64_t as_uint64() const;  // Non-negative integers only.
  double as_double() const;         // Any number.
  std::string_view as_string() const;

  // Arrays and objects.
  std::size_t size() const;
  JsonValue operator[](std::size_t index) const;  // Array element; throws if out of range.
  std::vector<JsonValue> elements() const;        // Array elements in order.

  // Objects.
  JsonValue at(std::string_view key) const;  // Throws if the key is missing.
  std::optional<JsonValue> find(std::string_view key) const;
  bool contains(std::string_view key) const { return find(key).has_value(); }
  std::vector<std::pair<std::string_view, JsonValue>> members() const;  // In file order.

  // Where this value sits in its document, such as "$.shape[1]".
  const std::string& path() const { return path_; }

 private:
  friend class JsonDocument;
  JsonValue(yyjson_val* val, std::string path) : val_(val), path_(std::move(path)) {}
  [[noreturn]] void fail(std::string_view expected) const;

  yyjson_val* val_;
  std::string path_;
};

// An immutable parsed JSON document. Move-only.
class JsonDocument {
 public:
  // Throws JsonError with the byte position of the first error.
  static JsonDocument parse(std::string_view text);
  // Throws JsonError naming the file if it cannot be read or parsed.
  static JsonDocument read_file(const std::filesystem::path& path);

  JsonValue root() const;

 private:
  struct Free {
    void operator()(yyjson_doc* doc) const;
  };
  explicit JsonDocument(std::unique_ptr<yyjson_doc, Free> doc) : doc_(std::move(doc)) {}
  std::unique_ptr<yyjson_doc, Free> doc_;
};

// Builds one JSON value in order, like a stream, and serializes it. Misuse (a value in an
// object without a key, a duplicate key, an unclosed container, a second root) throws
// JsonError, so the writer never produces JSON that JsonDocument would refuse.
//
//   JsonWriter w;
//   w.begin_object().key("query_id").value(std::uint64_t{3}).key("ids").array(ids).end_object();
//   std::string line = w.finish();
//
// Floating-point values are written in the shortest form that reads back to the same bits:
// a float as a float, a double as a double. NaN and infinity are refused.
class JsonWriter {
 public:
  JsonWriter();
  ~JsonWriter();
  JsonWriter(JsonWriter&&) noexcept;
  JsonWriter& operator=(JsonWriter&&) noexcept;
  JsonWriter(const JsonWriter&) = delete;
  JsonWriter& operator=(const JsonWriter&) = delete;

  JsonWriter& begin_object();
  JsonWriter& end_object();
  JsonWriter& begin_array();
  JsonWriter& end_array();
  JsonWriter& key(std::string_view key);

  JsonWriter& null();
  JsonWriter& value(bool v);
  JsonWriter& value(std::int64_t v);
  JsonWriter& value(std::uint64_t v);
  JsonWriter& value(std::int32_t v) { return value(std::int64_t{v}); }
  JsonWriter& value(std::uint32_t v) { return value(std::uint64_t{v}); }
  JsonWriter& value(float v);
  JsonWriter& value(double v);
  JsonWriter& value(std::string_view v);
  JsonWriter& value(const char* v) { return value(std::string_view(v)); }
  template <class T>
  JsonWriter& value_or_null(const std::optional<T>& v) {
    return v ? value(*v) : null();
  }

  // A whole array of numbers.
  JsonWriter& array(std::span<const std::int32_t> values);
  JsonWriter& array(std::span<const std::int64_t> values);
  JsonWriter& array(std::span<const float> values);

  // Serializes the finished value: compact on one line (for JSONL), or indented.
  std::string finish(bool pretty = false) const;

 private:
  void add(yyjson_mut_val* v);

  yyjson_mut_doc* doc_;
  yyjson_mut_val* root_ = nullptr;
  std::vector<yyjson_mut_val*> stack_;                 // Open containers, innermost last.
  std::vector<std::unordered_set<std::string>> keys_;  // Keys used in each open container.
  std::optional<std::string> pending_key_;
};

}  // namespace nanoinfer::io
