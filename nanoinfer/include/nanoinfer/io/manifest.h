#pragma once

// Manifests that the engine writes (docs/SPEC.md §6.1), in the schema that edgeexit/manifest.py
// reads: today for traces (§6.3). CUDA-free.

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/io/run_spec.h"

namespace nanoinfer::io {

// An upstream directory, pinned by the SHA-256 of its manifest.json.
struct ManifestInput {
  std::string kind;  // Its manifest's kind, such as "runspec".
  std::string path;  // As the run was given it.
  std::string manifest_sha256;
};

struct DeviceRecord {
  std::string name;
  std::string driver;  // Such as "580.196.07".
  std::string cuda;    // The CUDA runtime the engine was built with, such as "12.9".
  int sm_count = 0;
};

// The fields of a traces manifest that describe how its traces were made.
struct TracesManifest {
  std::string nanoinfer_commit;
  std::string model_id;
  std::string model_revision;
  std::string precision;                                 // Such as "bf16" (docs/SPEC.md §4.2).
  std::string lm_head_dtype;                             // Such as "bf16".
  std::map<std::string, std::string> checkpoint_sha256;  // Weight file name -> SHA-256.
  std::string benchmark;
  std::string split;
  std::optional<std::uint64_t> seed;  // seeds = [seed], or [null] when the run had none.
  Sampling sampling;                  // What decoding used: temperature 0 when greedy.
  DeviceRecord device;
  std::vector<ManifestInput> inputs;
};

// The fields above as compact JSON, in a fixed order. Two runs whose provenance is the same text
// make the same traces, so an interrupted run may only be resumed with the same provenance.
std::string provenance_json(const TracesManifest& m);

// The whole manifest.json text (schema version 1, kind "traces"): the fields above, plus
// `created_at` and `files`, each data file's name and SHA-256.
std::string manifest_json(const TracesManifest& m, std::string_view created_at,
                          const std::map<std::string, std::string>& files);

// The time as manifests write it, such as "2026-12-20T05:01:02Z" (UTC, whole seconds).
std::string utc_timestamp(std::chrono::system_clock::time_point t);

// Hashes `files` (names in `dir`) and writes dir/manifest.json, created now. Throws
// std::runtime_error if the manifest exists already or a file cannot be read.
void write_manifest(const std::filesystem::path& dir, const TracesManifest& m,
                    std::span<const std::string> files);

}  // namespace nanoinfer::io
