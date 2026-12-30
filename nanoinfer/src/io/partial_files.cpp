#include "partial_files.h"

#include <algorithm>
#include <iterator>
#include <sstream>
#include <vector>

#include "nanoinfer/io/json.h"

namespace nanoinfer::io {

namespace fs = std::filesystem;

namespace {

std::vector<std::string> split_lines(const std::string& text) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);) lines.push_back(line);
  return lines;
}

// The first top-level field at which two manifest texts (as manifest_json() writes them) differ.
std::string first_difference(const std::string& got, const std::string& want) {
  const auto a = split_lines(got);
  const auto b = split_lines(want);
  std::string field = "the manifest";
  for (std::size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
    const std::string& line = i < a.size() ? a[i] : b[i];
    if (line.starts_with("    \"")) field = line.substr(5, line.find('"', 5) - 5);
    if (i >= a.size() || i >= b.size() || a[i] != b[i]) return field;
  }
  return field;
}

}  // namespace

fs::path partial(const fs::path& path) { return fs::path(path) += ".partial"; }

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  return std::string(std::istreambuf_iterator<char>(in), {});
}

void check_same_manifest(const fs::path& path, const ManifestText& want,
                         const std::map<std::string, std::string>& files, const std::string& what) {
  const std::string left = read_text(path);
  std::string created_at;
  try {
    created_at = JsonDocument::parse(left).root().at("created_at").as_string();
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(path.string() + ": " + e.what());
  }
  if (const std::string text = want(created_at, files); left != text) {
    throw std::runtime_error(path.parent_path().string() + " " + what + " with another " +
                             first_difference(left, text) +
                             ": resume it with the settings it was started with, or use another "
                             "directory");
  }
}

}  // namespace nanoinfer::io
