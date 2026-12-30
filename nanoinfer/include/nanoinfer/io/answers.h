#pragma once

// Requests for exit answers, and the directory that holds the answers (docs/SPEC.md §5, §6.6).
// CUDA-free.

#include <compare>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/io/manifest.h"

namespace nanoinfer::io {

// What identifies an exit answer within one set of traces.
struct AnswerKey {
  std::uint32_t query_id = 0;
  std::int64_t position = 0;         // The output tokens kept.
  std::uint32_t exit_suffix_id = 0;  // The exit suffix's variant in the run spec.
  auto operator<=>(const AnswerKey&) const = default;
};

struct AnswerRecord {
  AnswerKey key;
  std::optional<std::uint64_t> seed;     // The trace's.
  std::vector<std::int32_t> output_ids;  // After the exit suffix; ends with EOS if there was one.
  std::string_view finish_reason;        // "eos" or "max_tokens".
};

// One line of answers.jsonl, without the newline.
std::string answer_json(const AnswerRecord& r);

// Reads a requests file: JSONL with query_id, position, and exit_suffix_id. Returns the distinct
// keys in increasing order. Throws std::runtime_error naming the file and line.
std::vector<AnswerKey> read_answer_requests(const std::filesystem::path& path);

// The output directory of `nanoinfer answers`, which is also its cache: each run adds the answers
// that the directory does not have.
//
// answers.jsonl is in key order, so its bytes do not depend on the runs that made it. While a run
// goes on, new answers go to answers.jsonl.partial, beside manifest.json.partial. A run that stops
// can be resumed, and a complete directory stays readable until commit() replaces its files.
class AnswerCache {
 public:
  // Opens `dir`, created if missing. Throws std::runtime_error, changing nothing but creating
  // `dir`, if its manifest differs from this one in more than created_at and the file hashes
  // (naming the field), if answers.jsonl changed since its manifest was written, or if there is an
  // answers.jsonl without a manifest.
  AnswerCache(std::filesystem::path dir, ManifestText manifest);

  std::size_t size() const { return lines_.size(); }
  bool contains(const AnswerKey& key) const { return lines_.contains(key); }

  // Adds an answer, and writes it to disk. Throws std::invalid_argument if its key is there.
  void add(const AnswerRecord& r);

  // Writes answers.jsonl and the manifest, unless nothing was added to a complete directory.
  void commit();

 private:
  void begin();  // Starts the partial files.

  std::filesystem::path dir_;
  ManifestText manifest_;
  std::map<AnswerKey, std::string> lines_;
  bool complete_ = false;  // The directory has a manifest and all of lines_.
  std::ofstream out_;      // answers.jsonl.partial, once something was added.
};

}  // namespace nanoinfer::io
