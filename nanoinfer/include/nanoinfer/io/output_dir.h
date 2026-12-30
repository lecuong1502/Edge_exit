#pragma once

// The output directory of a run that writes its records query by query: `nanoinfer generate` and
// `nanoinfer signals` (docs/SPEC.md §5). CUDA-free.
//
// While a run goes on, each data file is named <name>.partial, and manifest.json.partial holds the
// manifest the run will write. commit() renames the data files and writes manifest.json last, so
// a directory with a manifest is complete. A run that stops before then can be resumed: run again
// with the same manifest, and the records it finished are kept.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "nanoinfer/io/manifest.h"

namespace nanoinfer::io {

class OutputDir {
 public:
  // Opens `dir` (created if missing) for a run that writes one line per query to each of `files`,
  // in the order of `query_ids`, raw bytes to each of `binaries`, and then the manifest. A file
  // name may have a directory, such as "signals/eat@1.jsonl". A run with binaries cannot be
  // resumed: `may_resume` must be false.
  //
  // If `dir` holds an interrupted run (manifest.json.partial) whose manifest, but for its
  // created_at, is this one, and which wrote the same files, keeps the longest run of complete
  // records that every file has, each the query at its place in `query_ids`, drops the rest, and
  // resumes after them. .partial data files left without a manifest.json.partial are overwritten.
  //
  // Throws std::runtime_error, changing nothing but creating `dir`, if check() does, or if an
  // interrupted run has another manifest (naming the first field that differs) or other files.
  OutputDir(std::filesystem::path dir, ManifestText manifest, std::vector<std::string> files,
            std::span<const std::uint32_t> query_ids, bool may_resume,
            const std::vector<std::string>& binaries = {});

  // The checks that need no manifest, so that a run can make them before the slow work of making
  // one (hashing the weights): throws std::runtime_error if `dir` holds manifest.json; if it holds
  // a data file of `files` but no manifest.json.partial; if it holds an interrupted run and
  // `may_resume` is false; or if `dir` cannot be created. Creates it.
  static void check(const std::filesystem::path& dir, std::span<const std::string> files,
                    bool may_resume);

  // Records kept from an interrupted run: the run goes on with query_ids[resumed()].
  std::size_t resumed() const { return resumed_; }

  // Appends one query's records, lines[i] to files[i], each with a newline, and flushes them.
  // Throws std::invalid_argument unless there is one line per file.
  void write_records(std::span<const std::string> lines);

  // Appends `bytes` to binaries[i].
  void write_binary(std::size_t i, std::span<const std::byte> bytes);

  // Renames each <name>.partial to <name>, writes manifest.json with their hashes, and removes
  // manifest.json.partial. A run stopped in the middle of it can still be resumed.
  void commit();

 private:
  std::filesystem::path dir_;
  ManifestText manifest_;
  std::vector<std::string> files_;  // The binaries follow the record files.
  std::size_t record_files_ = 0;
  std::vector<std::ofstream> out_;
  std::size_t resumed_ = 0;
};

}  // namespace nanoinfer::io
