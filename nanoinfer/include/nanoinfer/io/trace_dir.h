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
  // resumes after them. Data files left without a manifest.json.partial are overwritten.
  //
  // Throws std::runtime_error, changing nothing, if manifest.json or a data file exists; if an
  // interrupted run has another manifest (naming the first field that differs) or other files;
  // or if there is one and `may_resume` is false.
  TraceDir(std::filesystem::path dir, const TracesManifest& manifest,
           std::vector<std::string> files, std::span<const std::uint32_t> query_ids,
           bool may_resume);

  // Records kept from an interrupted run: the run goes on with query_ids[resumed()].
  std::size_t resumed() const { return resumed_; }

  // Appends `line` and a newline to files[file], and flushes it.
  void write_line(std::size_t file, const std::string& line);

  // Renames each <name>.partial to <name>, writes manifest.json with their hashes, and removes
  // manifest.json.partial.
  void commit();

 private:
  std::filesystem::path dir_;
  TracesManifest manifest_;
  std::vector<std::string> files_;
  std::vector<std::ofstream> out_;
  std::size_t resumed_ = 0;
};

}  // namespace nanoinfer::io
