#include "nanoinfer/io/records.h"

#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>

#include "nanoinfer/io/sha256.h"

namespace nanoinfer::io {

std::string read_listed(const std::filesystem::path& dir,
                        const std::map<std::string, std::string>& files, const std::string& name) {
  const std::string path = (dir / "manifest.json").string();
  const auto listed = files.find(name);
  if (listed == files.end()) throw std::runtime_error(path + ": does not list " + name);
  std::ifstream in(dir / name, std::ios::binary);
  if (!in) throw std::runtime_error(path + ": cannot read listed file " + name);
  std::string text(std::istreambuf_iterator<char>(in), {});
  if (sha256_hex(std::as_bytes(std::span(text))) != listed->second) {
    throw std::runtime_error(path + ": the SHA-256 of " + name + " does not match the manifest");
  }
  return text;
}

void each_record(const std::filesystem::path& path, std::string_view text,
                 const std::function<void(const JsonValue&)>& f) {
  for (int number = 1; !text.empty(); ++number) {
    const std::size_t end = text.find('\n');
    try {
      const JsonDocument doc = JsonDocument::parse(text.substr(0, end));
      f(doc.root());
    } catch (const std::runtime_error& e) {
      throw std::runtime_error(path.string() + ":" + std::to_string(number) + ": " + e.what());
    }
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
  }
}

std::uint32_t record_query_id(const JsonValue& record) {
  const std::uint64_t id = record.at("query_id").as_uint64();
  if (id > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("query_id does not fit in 32 bits");
  }
  return static_cast<std::uint32_t>(id);
}

std::optional<std::uint64_t> record_seed(const JsonValue& record) {
  const JsonValue v = record.at("seed");
  return v.is_null() ? std::nullopt : std::optional(v.as_uint64());
}

std::vector<std::int32_t> record_token_ids(const JsonValue& array) {
  std::vector<std::int32_t> ids;
  for (const JsonValue& v : array.elements()) {
    const std::int64_t id = v.as_int64();
    if (id < 0 || id > std::numeric_limits<std::int32_t>::max()) {
      throw std::runtime_error(v.path() + ": not a token ID");
    }
    ids.push_back(static_cast<std::int32_t>(id));
  }
  return ids;
}

}  // namespace nanoinfer::io
