#include "nanoinfer/io/trace_dir.h"

#include <algorithm>
#include <chrono>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>

#include "nanoinfer/io/json.h"

namespace nanoinfer::io {

namespace {

namespace fs = std::filesystem;

fs::path partial(const fs::path& path) { return fs::path(path) += ".partial"; }

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  return std::string(std::istreambuf_iterator<char>(in), {});
}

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

// How many lines from the start of `text` are complete records of query_ids[0], [1], ...: each
// ends with a newline and is a JSON object whose query_id is the one at its place.
std::size_t complete_records(const std::string& text, std::span<const std::uint32_t> query_ids) {
  std::size_t count = 0;
  std::size_t start = 0;
  while (count < query_ids.size()) {
    const std::size_t end = text.find('\n', start);
    if (end == std::string::npos) break;  // Cut off while it was written.
    try {
      const JsonDocument doc =
          JsonDocument::parse(std::string_view(text).substr(start, end - start));
      if (doc.root().at("query_id").as_uint64() != query_ids[count]) break;
    } catch (const std::runtime_error&) {
      break;
    }
    ++count;
    start = end + 1;
  }
  return count;
}

// The first `count` lines of `text`, each with its newline.
std::string first_lines(const std::string& text, std::size_t count) {
  std::size_t end = 0;
  for (std::size_t i = 0; i < count; ++i) end = text.find('\n', end) + 1;
  return text.substr(0, end);
}

}  // namespace

void TraceDir::check(const fs::path& dir, std::span<const std::string> files, bool may_resume) {
  if (fs::exists(dir / "manifest.json")) {
    throw std::runtime_error((dir / "manifest.json").string() + " exists already");
  }
  if (fs::exists(partial(dir / "manifest.json"))) {
    if (!may_resume) {
      throw std::runtime_error(dir.string() +
                               " holds an interrupted run, and this run cannot resume one: "
                               "use another directory, or delete its .partial files");
    }
  } else {  // Data files without either manifest are not a run this one may replace.
    for (const std::string& name : files) {
      if (fs::exists(dir / name)) {
        throw std::runtime_error((dir / name).string() + " exists already");
      }
    }
  }
  fs::create_directories(dir);
}

TraceDir::TraceDir(fs::path dir, const TracesManifest& manifest, std::vector<std::string> files,
                   std::span<const std::uint32_t> query_ids, bool may_resume)
    : dir_(std::move(dir)), manifest_(manifest), files_(std::move(files)) {
  check(dir_, files_, may_resume);
  std::map<std::string, std::string> unhashed;
  for (const std::string& name : files_) unhashed[name] = "";
  const fs::path manifest_partial = partial(dir_ / "manifest.json");
  std::vector<std::string> kept;  // The records each file keeps, when resuming.
  const bool resuming = fs::exists(manifest_partial);
  if (resuming) {
    const std::string left = read_text(manifest_partial);
    std::string created_at;
    try {
      created_at = JsonDocument::parse(left).root().at("created_at").as_string();
    } catch (const std::runtime_error& e) {
      throw std::runtime_error(manifest_partial.string() + ": " + e.what());
    }
    if (const std::string want = manifest_json(manifest_, created_at, unhashed); left != want) {
      throw std::runtime_error(
          dir_.string() + " holds an interrupted run with another " + first_difference(left, want) +
          ": resume it with the settings it was started with, or use another directory");
    }
    std::vector<std::string> texts;
    std::size_t count = query_ids.size();
    for (const std::string& name : files_) {
      // A run stopped inside commit() may have renamed some files already.
      const fs::path path = fs::exists(partial(dir_ / name)) ? partial(dir_ / name) : dir_ / name;
      texts.push_back(fs::exists(path) ? read_text(path) : std::string());
      count = std::min(count, complete_records(texts.back(), query_ids));
    }
    for (const std::string& text : texts) kept.push_back(first_lines(text, count));
    resumed_ = count;
  } else {
    std::ofstream out(manifest_partial);
    out << manifest_json(manifest_, utc_timestamp(std::chrono::system_clock::now()), unhashed);
    if (!out.flush()) throw std::runtime_error("cannot write " + manifest_partial.string());
  }
  for (std::size_t i = 0; i < files_.size(); ++i) {
    const fs::path path = partial(dir_ / files_[i]);
    out_.emplace_back(path, std::ios::binary | std::ios::trunc);
    if (resuming) out_.back() << kept[i] << std::flush;
    if (!out_.back()) throw std::runtime_error("cannot write " + path.string());
    fs::remove(dir_ / files_[i]);  // What an interrupted commit() renamed, now kept above.
  }
}

void TraceDir::write_records(std::span<const std::string> lines) {
  if (lines.size() != files_.size()) {
    throw std::invalid_argument("TraceDir: " + std::to_string(lines.size()) + " records for " +
                                std::to_string(files_.size()) + " files");
  }
  for (std::size_t i = 0; i < files_.size(); ++i) {
    out_[i] << lines[i] << '\n' << std::flush;
    if (!out_[i]) throw std::runtime_error("cannot write " + partial(dir_ / files_[i]).string());
  }
}

void TraceDir::commit() {
  for (std::size_t i = 0; i < files_.size(); ++i) {
    out_[i].close();
    fs::rename(partial(dir_ / files_[i]), dir_ / files_[i]);
  }
  write_manifest(dir_, manifest_, files_);
  fs::remove(partial(dir_ / "manifest.json"));
}

}  // namespace nanoinfer::io
