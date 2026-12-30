#pragma once

// Manifests (docs/SPEC.md §6.1), in the schema of edgeexit/manifest.py: the engine writes those of
// traces (§6.3), signals (§6.4), exit answers (§6.6), and exit decisions (§6.5), and reads those of
// the quantized models it runs (§4.2), of traces, and of signals. CUDA-free.

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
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

// The whole manifest.json text (schema version 1, kind "traces"): the fields above, plus
// `created_at` and `files`, each data file's name and SHA-256. It writes the fields of the schema
// and no others; two runs whose manifests differ only in those two make the same traces.
std::string manifest_json(const TracesManifest& m, std::string_view created_at,
                          const std::map<std::string, std::string>& files);

// The whole manifest.json text of kind "signals": the fields of the traces manifest, plus the
// extractors as name@version. `m.inputs` has the traces.
std::string signals_manifest_json(const TracesManifest& m, std::span<const std::string> extractors,
                                  std::string_view created_at,
                                  const std::map<std::string, std::string>& files);

// The whole manifest.json text of kind "answers". `m.sampling` is that of the exit answers.
std::string answers_manifest_json(const TracesManifest& m, std::string_view created_at,
                                  const std::map<std::string, std::string>& files);

struct TracesManifestFile {
  TracesManifest manifest;
  std::map<std::string, std::string> files;  // File name -> SHA-256.
  std::string manifest_sha256;
};

// Reads dir/manifest.json, which must be of kind "traces". The caller checks the hashes of the
// files it reads. Throws std::runtime_error naming the file and the problem.
TracesManifestFile read_traces_manifest(const std::filesystem::path& dir);

// What the engine needs from the manifest of a quantized model.
struct QuantizedModel {
  std::string model_id;  // The BF16 model it was made from, and its revision.
  std::string model_revision;
  std::string precision;                                 // Such as "w4-awq".
  std::map<std::string, std::string> checkpoint_sha256;  // Weight file name -> SHA-256.
  std::string manifest_sha256;
};

// Reads dir/manifest.json, which must be of kind "quantized_model". Checks the SHA-256 of every
// file it lists except the weights: hashing those takes a while, so the caller compares them with
// `checkpoint_sha256`. Throws std::runtime_error naming the file and the problem.
QuantizedModel read_quantized_model(const std::filesystem::path& dir);

// What replay needs from the manifest of a signals directory.
struct SignalsManifest {
  std::string model_id;
  std::string model_revision;
  std::string precision;
  std::string benchmark;
  std::string split;
  std::vector<std::optional<std::uint64_t>> seeds;
  std::vector<std::string> extractors;       // As name@version.
  std::vector<ManifestInput> inputs;         // The traces the signals were computed over.
  std::map<std::string, std::string> files;  // File name -> SHA-256.
  std::string manifest_sha256;
};

// Reads dir/manifest.json, which must be of kind "signals" and have every field of that kind. The
// caller checks the hashes of the files it reads. Throws std::runtime_error naming the file and the
// problem.
SignalsManifest read_signals_manifest(const std::filesystem::path& dir);

// The fields of a decisions manifest.
struct DecisionsManifest {
  std::string nanoinfer_commit;
  std::string model_id;
  std::string model_revision;
  std::string precision;
  std::string benchmark;
  std::string split;
  std::vector<std::optional<std::uint64_t>> seeds;
  std::vector<std::string> extractors;  // Those the rules read.
  std::vector<ManifestInput> inputs;
};

// The whole manifest.json text of kind "decisions".
std::string manifest_json(const DecisionsManifest& m, std::string_view created_at,
                          const std::map<std::string, std::string>& files);

// The time as manifests write it, such as "2026-12-20T05:01:02Z" (UTC, whole seconds).
std::string utc_timestamp(std::chrono::system_clock::time_point t);

// What manifest_json() and its kin make of a run's fields: the manifest's text, given `created_at`
// and the SHA-256 of each data file.
using ManifestText = std::function<std::string(std::string_view created_at,
                                               const std::map<std::string, std::string>& files)>;

ManifestText manifest_text(TracesManifest m);

// Hashes `files` (names in `dir`) and writes dir/manifest.json, created now. Throws
// std::runtime_error if the manifest exists already or a file cannot be read.
void write_manifest(const std::filesystem::path& dir, const ManifestText& text,
                    std::span<const std::string> files);
void write_manifest(const std::filesystem::path& dir, const TracesManifest& m,
                    std::span<const std::string> files);
void write_manifest(const std::filesystem::path& dir, const DecisionsManifest& m,
                    std::span<const std::string> files);

}  // namespace nanoinfer::io
