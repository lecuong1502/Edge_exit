#include "nanoinfer/io/json.h"

#include <yyjson.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>

namespace nanoinfer::io {

namespace {

const char* type_name(yyjson_val* v) {
  if (yyjson_is_null(v)) return "null";
  if (yyjson_is_bool(v)) return "a boolean";
  if (yyjson_is_int(v)) return "an integer";
  if (yyjson_is_real(v)) return "a real number";
  if (yyjson_is_str(v)) return "a string";
  if (yyjson_is_arr(v)) return "an array";
  if (yyjson_is_obj(v)) return "an object";
  return "an unknown value";
}

std::string child_path(const std::string& parent, std::string_view key) {
  return parent + "." + std::string(key);
}

std::string child_path(const std::string& parent, std::size_t index) {
  return parent + "[" + std::to_string(index) + "]";
}

// Refuses an object with a duplicate key anywhere below `v`.
void check_unique_keys(yyjson_val* v, const std::string& path) {
  if (yyjson_is_arr(v)) {
    std::size_t i = 0;
    yyjson_val* elem;
    yyjson_arr_iter it = yyjson_arr_iter_with(v);
    while ((elem = yyjson_arr_iter_next(&it)) != nullptr) {
      check_unique_keys(elem, child_path(path, i++));
    }
  } else if (yyjson_is_obj(v)) {
    std::unordered_set<std::string_view> seen;
    yyjson_val* key;
    yyjson_obj_iter it = yyjson_obj_iter_with(v);
    while ((key = yyjson_obj_iter_next(&it)) != nullptr) {
      const std::string_view k(yyjson_get_str(key), yyjson_get_len(key));
      if (!seen.insert(k).second) {
        throw JsonError("JSON object at " + path + " has a duplicate key '" + std::string(k) + "'");
      }
      check_unique_keys(yyjson_obj_iter_get_val(key), child_path(path, k));
    }
  }
}

}  // namespace

// ---- JsonValue ----

void JsonValue::fail(std::string_view expected) const {
  throw JsonError("JSON value at " + path_ + " is " + type_name(val_) + ", expected " +
                  std::string(expected));
}

bool JsonValue::is_null() const { return yyjson_is_null(val_); }
bool JsonValue::is_bool() const { return yyjson_is_bool(val_); }
bool JsonValue::is_number() const { return yyjson_is_num(val_); }
bool JsonValue::is_integer() const { return yyjson_is_int(val_); }
bool JsonValue::is_string() const { return yyjson_is_str(val_); }
bool JsonValue::is_array() const { return yyjson_is_arr(val_); }
bool JsonValue::is_object() const { return yyjson_is_obj(val_); }

bool JsonValue::as_bool() const {
  if (!is_bool()) fail("a boolean");
  return yyjson_get_bool(val_);
}

std::int64_t JsonValue::as_int64() const {
  if (yyjson_is_sint(val_)) return yyjson_get_sint(val_);
  if (yyjson_is_uint(val_)) {
    const std::uint64_t u = yyjson_get_uint(val_);
    if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      throw JsonError("JSON value at " + path_ + " (" + std::to_string(u) +
                      ") does not fit in int64");
    }
    return static_cast<std::int64_t>(u);
  }
  fail("an integer");
}

std::uint64_t JsonValue::as_uint64() const {
  if (yyjson_is_uint(val_)) return yyjson_get_uint(val_);
  if (yyjson_is_sint(val_)) {
    throw JsonError("JSON value at " + path_ + " (" + std::to_string(yyjson_get_sint(val_)) +
                    ") is negative, expected a non-negative integer");
  }
  fail("a non-negative integer");
}

double JsonValue::as_double() const {
  if (!is_number()) fail("a number");
  return yyjson_get_num(val_);
}

std::string_view JsonValue::as_string() const {
  if (!is_string()) fail("a string");
  return {yyjson_get_str(val_), yyjson_get_len(val_)};
}

std::size_t JsonValue::size() const {
  if (!is_array() && !is_object()) fail("an array or an object");
  return yyjson_get_len(val_);
}

JsonValue JsonValue::operator[](std::size_t index) const {
  if (!is_array()) fail("an array");
  if (index >= yyjson_arr_size(val_)) {
    throw JsonError("JSON array at " + path_ + " has " + std::to_string(yyjson_arr_size(val_)) +
                    " elements; index " + std::to_string(index) + " is out of range");
  }
  return {yyjson_arr_get(val_, index), child_path(path_, index)};
}

std::vector<JsonValue> JsonValue::elements() const {
  if (!is_array()) fail("an array");
  std::vector<JsonValue> out;
  out.reserve(yyjson_arr_size(val_));
  yyjson_val* elem;
  yyjson_arr_iter it = yyjson_arr_iter_with(val_);
  while ((elem = yyjson_arr_iter_next(&it)) != nullptr) {
    out.push_back(JsonValue(elem, child_path(path_, out.size())));
  }
  return out;
}

std::optional<JsonValue> JsonValue::find(std::string_view key) const {
  if (!is_object()) fail("an object");
  yyjson_val* v = yyjson_obj_getn(val_, key.data(), key.size());
  if (v == nullptr) return std::nullopt;
  return JsonValue(v, child_path(path_, key));
}

JsonValue JsonValue::at(std::string_view key) const {
  auto v = find(key);
  if (!v) {
    throw JsonError("JSON object at " + path_ + " has no key '" + std::string(key) + "'");
  }
  return *v;
}

std::vector<std::pair<std::string_view, JsonValue>> JsonValue::members() const {
  if (!is_object()) fail("an object");
  std::vector<std::pair<std::string_view, JsonValue>> out;
  out.reserve(yyjson_obj_size(val_));
  yyjson_val* key;
  yyjson_obj_iter it = yyjson_obj_iter_with(val_);
  while ((key = yyjson_obj_iter_next(&it)) != nullptr) {
    const std::string_view k(yyjson_get_str(key), yyjson_get_len(key));
    out.emplace_back(k, JsonValue(yyjson_obj_iter_get_val(key), child_path(path_, k)));
  }
  return out;
}

// ---- JsonDocument ----

void JsonDocument::Free::operator()(yyjson_doc* doc) const { yyjson_doc_free(doc); }

JsonDocument JsonDocument::parse(std::string_view text) {
  if (text.empty()) throw JsonError("JSON input is empty");
  yyjson_read_err err{};
  // Without YYJSON_READ_INSITU the reader does not modify its input.
  yyjson_doc* raw = yyjson_read_opts(const_cast<char*>(text.data()), text.size(),
                                     YYJSON_READ_NOFLAG, nullptr, &err);
  if (raw == nullptr) {
    throw JsonError("invalid JSON at byte position " + std::to_string(err.pos) + ": " +
                    (err.msg != nullptr ? err.msg : "unknown error"));
  }
  JsonDocument doc{std::unique_ptr<yyjson_doc, Free>(raw)};
  check_unique_keys(yyjson_doc_get_root(raw), "$");
  return doc;
}

JsonDocument JsonDocument::read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw JsonError("cannot open JSON file " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  if (in.bad()) throw JsonError("cannot read JSON file " + path.string());
  try {
    return parse(ss.str());
  } catch (const JsonError& e) {
    throw JsonError(path.string() + ": " + e.what());
  }
}

JsonValue JsonDocument::root() const { return {yyjson_doc_get_root(doc_.get()), "$"}; }

// ---- JsonWriter ----

JsonWriter::JsonWriter() : doc_(yyjson_mut_doc_new(nullptr)) {
  if (doc_ == nullptr) throw std::bad_alloc();
}

JsonWriter::~JsonWriter() {
  if (doc_ != nullptr) yyjson_mut_doc_free(doc_);
}

JsonWriter::JsonWriter(JsonWriter&& other) noexcept
    : doc_(std::exchange(other.doc_, nullptr)),
      root_(std::exchange(other.root_, nullptr)),
      stack_(std::move(other.stack_)),
      keys_(std::move(other.keys_)),
      pending_key_(std::move(other.pending_key_)) {}

JsonWriter& JsonWriter::operator=(JsonWriter&& other) noexcept {
  if (this != &other) {
    if (doc_ != nullptr) yyjson_mut_doc_free(doc_);
    doc_ = std::exchange(other.doc_, nullptr);
    root_ = std::exchange(other.root_, nullptr);
    stack_ = std::move(other.stack_);
    keys_ = std::move(other.keys_);
    pending_key_ = std::move(other.pending_key_);
  }
  return *this;
}

void JsonWriter::add(yyjson_mut_val* v) {
  if (v == nullptr) throw std::bad_alloc();
  if (stack_.empty()) {
    if (root_ != nullptr) throw JsonError("JsonWriter: a second top-level value");
    root_ = v;
    yyjson_mut_doc_set_root(doc_, v);
    return;
  }
  yyjson_mut_val* top = stack_.back();
  if (yyjson_mut_is_obj(top)) {
    if (!pending_key_) throw JsonError("JsonWriter: a value inside an object needs a key first");
    yyjson_mut_val* k = yyjson_mut_strncpy(doc_, pending_key_->data(), pending_key_->size());
    if (k == nullptr || !yyjson_mut_obj_add(top, k, v)) throw std::bad_alloc();
    pending_key_.reset();
  } else if (!yyjson_mut_arr_append(top, v)) {
    throw std::bad_alloc();
  }
}

JsonWriter& JsonWriter::begin_object() {
  yyjson_mut_val* v = yyjson_mut_obj(doc_);
  add(v);
  stack_.push_back(v);
  keys_.emplace_back();
  return *this;
}

JsonWriter& JsonWriter::begin_array() {
  yyjson_mut_val* v = yyjson_mut_arr(doc_);
  add(v);
  stack_.push_back(v);
  keys_.emplace_back();
  return *this;
}

JsonWriter& JsonWriter::end_object() {
  if (stack_.empty() || !yyjson_mut_is_obj(stack_.back())) {
    throw JsonError("JsonWriter: end_object without an open object");
  }
  if (pending_key_) throw JsonError("JsonWriter: key '" + *pending_key_ + "' has no value");
  stack_.pop_back();
  keys_.pop_back();
  return *this;
}

JsonWriter& JsonWriter::end_array() {
  if (stack_.empty() || !yyjson_mut_is_arr(stack_.back())) {
    throw JsonError("JsonWriter: end_array without an open array");
  }
  stack_.pop_back();
  keys_.pop_back();
  return *this;
}

JsonWriter& JsonWriter::key(std::string_view key) {
  if (stack_.empty() || !yyjson_mut_is_obj(stack_.back())) {
    throw JsonError("JsonWriter: key '" + std::string(key) + "' outside an object");
  }
  if (pending_key_) {
    throw JsonError("JsonWriter: key '" + std::string(key) + "' follows key '" + *pending_key_ +
                    "', which has no value");
  }
  if (!keys_.back().emplace(key).second) {
    throw JsonError("JsonWriter: duplicate key '" + std::string(key) + "'");
  }
  pending_key_ = std::string(key);
  return *this;
}

JsonWriter& JsonWriter::null() {
  add(yyjson_mut_null(doc_));
  return *this;
}

JsonWriter& JsonWriter::value(bool v) {
  add(yyjson_mut_bool(doc_, v));
  return *this;
}

JsonWriter& JsonWriter::value(std::int64_t v) {
  add(yyjson_mut_sint(doc_, v));
  return *this;
}

JsonWriter& JsonWriter::value(std::uint64_t v) {
  add(yyjson_mut_uint(doc_, v));
  return *this;
}

JsonWriter& JsonWriter::value(float v) {
  add(yyjson_mut_float(doc_, v));
  return *this;
}

JsonWriter& JsonWriter::value(double v) {
  add(yyjson_mut_double(doc_, v));
  return *this;
}

JsonWriter& JsonWriter::value(std::string_view v) {
  add(yyjson_mut_strncpy(doc_, v.data(), v.size()));
  return *this;
}

JsonWriter& JsonWriter::array(std::span<const std::int32_t> values) {
  begin_array();
  for (std::int32_t v : values) value(v);
  return end_array();
}

JsonWriter& JsonWriter::array(std::span<const std::int64_t> values) {
  begin_array();
  for (std::int64_t v : values) value(v);
  return end_array();
}

JsonWriter& JsonWriter::array(std::span<const float> values) {
  begin_array();
  for (float v : values) value(v);
  return end_array();
}

std::string JsonWriter::finish(bool pretty) const {
  if (root_ == nullptr) throw JsonError("JsonWriter: nothing was written");
  if (!stack_.empty()) {
    throw JsonError("JsonWriter: " + std::to_string(stack_.size()) + " unclosed container(s)");
  }
  yyjson_write_err err{};
  std::size_t len = 0;
  char* out = yyjson_mut_write_opts(doc_, pretty ? YYJSON_WRITE_PRETTY : YYJSON_WRITE_NOFLAG,
                                    nullptr, &len, &err);
  if (out == nullptr) {
    throw JsonError(std::string("JsonWriter: cannot serialize: ") +
                    (err.msg != nullptr ? err.msg : "unknown error"));
  }
  std::string s(out, len);
  std::free(out);
  return s;
}

}  // namespace nanoinfer::io
