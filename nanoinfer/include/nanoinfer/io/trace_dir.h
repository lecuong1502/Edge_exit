#pragma once

// The output directory of `nanoinfer generate` (docs/SPEC.md §5, §6.3). CUDA-free.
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

class TraceDir {
 public:
  // Opens `dir` (created if missing) for a run that writes one line per query to each of `files`,
  // in the order of `query_ids`, and then `manifest`.
  //
  // If `dir` holds an interrupted run (manifest.json.partial) whose manifest, but for its
  // created_at, is `manifest`, and which wrote the same files, keeps the longest run of complete
  // records that every file has, each the query at its place in `query_ids`, drops the rest, and
  // resumes after them. .partial data files left without a manifest.json.partial are overwritten.
  //
  // Throws std::runtime_error, changing nothing but creating `dir`, if check() does, or if an
  // interrupted run has another manifest (naming the first field that differs) or other files.
  TraceDir(std::filesystem::path dir, const TracesManifest& manifest,
           std::vector<std::string> files, std::span<const std::uint32_t> query_ids,
           bool may_resume);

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

  // Renames each <name>.partial to <name>, writes manifest.json with their hashes, and removes
  // manifest.json.partial. A run stopped in the middle of it can still be resumed.
  void commit();

 private:
  std::filesystem::path dir_;
  TracesManifest manifest_;
  std::vector<std::string> files_;
  std::vector<std::ofstream> out_;
  std::size_t resumed_ = 0;
};

}  // namespace nanoinfer::io
