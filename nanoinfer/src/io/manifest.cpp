#include "nanoinfer/io/manifest.h"

#include <ctime>
#include <fstream>
#include <stdexcept>
#include <utility>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"

namespace nanoinfer::io {

namespace {

constexpr std::int64_t kSchemaVersion = 1;

void write_seeds(JsonWriter& w, const std::vector<std::optional<std::uint64_t>>& seeds) {
  w.key("seeds").begin_array();
  for (const auto& seed : seeds) w.value_or_null(seed);
  w.end_array();
}

void write_inputs(JsonWriter& w, const std::vector<ManifestInput>& inputs) {
  w.key("inputs").begin_array();
  for (const ManifestInput& in : inputs) {
    w.begin_object()
        .key("kind")
        .value(in.kind)
        .key("path")
        .value(in.path)
        .key("manifest_sha256")
        .value(in.manifest_sha256)
        .end_object();
  }
  w.end_array();
}

void write_extractors(JsonWriter& w, std::span<const std::string> extractors) {
  w.key("extractors").begin_array();
  for (const std::string& name : extractors) w.value(name);
  w.end_array();
}

// Every field of `m`, as members of the open object.
void write_fields(JsonWriter& w, const TracesManifest& m) {
  w.key("nanoinfer_commit").value(m.nanoinfer_commit);
  w.key("model_id").value(m.model_id).key("model_revision").value(m.model_revision);
  w.key("precision").value(m.precision).key("lm_head_dtype").value(m.lm_head_dtype);
  w.key("checkpoint_sha256").begin_object();
  for (const auto& [name, digest] : m.checkpoint_sha256) w.key(name).value(digest);
  w.end_object();
  w.key("benchmark").value(m.benchmark).key("split").value(m.split);
  write_seeds(w, {m.seed});
  w.key("sampling")
      .begin_object()
      .key("temperature")
      .value(m.sampling.temperature)
      .key("top_p")
      .value(m.sampling.top_p)
      .key("top_k")
      .value(m.sampling.top_k)
      .key("max_new_tokens")
      .value(m.sampling.max_new_tokens)
      .end_object();
  w.key("device")
      .begin_object()
      .key("name")
      .value(m.device.name)
      .key("driver")
      .value(m.device.driver)
      .key("cuda")
      .value(m.device.cuda)
      .key("sm_count")
      .value(std::int64_t{m.device.sm_count})
      .end_object();
  write_inputs(w, m.inputs);
}

void write_fields(JsonWriter& w, const DecisionsManifest& m) {
  w.key("nanoinfer_commit").value(m.nanoinfer_commit);
  w.key("model_id").value(m.model_id).key("model_revision").value(m.model_revision);
  w.key("precision").value(m.precision);
  w.key("benchmark").value(m.benchmark).key("split").value(m.split);
  write_seeds(w, m.seeds);
  write_extractors(w, m.extractors);
  write_inputs(w, m.inputs);
}

struct SignalsFields {
  const TracesManifest& run;
  std::span<const std::string> extractors;
};

void write_fields(JsonWriter& w, const SignalsFields& m) {
  write_fields(w, m.run);
  write_extractors(w, m.extractors);
}

template <class Manifest>
std::string text_of_kind(std::string_view kind, const Manifest& m, std::string_view created_at,
                         const std::map<std::string, std::string>& files) {
  JsonWriter w;
  w.begin_object().key("schema_version").value(kSchemaVersion).key("kind").value(kind);
  w.key("created_at").value(created_at);
  write_fields(w, m);
  w.key("files").begin_object();
  for (const auto& [name, digest] : files) w.key(name).value(digest);
  w.end_object().end_object();
  return w.finish(/*pretty=*/true) + "\n";
}

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& what) {
  throw std::runtime_error(path.string() + ": " + what);
}

// Refuses a manifest of another schema version or kind.
void check_kind(const std::filesystem::path& path, const JsonValue& m, std::string_view kind) {
  if (const auto v = m.at("schema_version").as_int64(); v != kSchemaVersion) {
    fail(path, "schema_version " + std::to_string(v) + ", this reader supports " +
                   std::to_string(kSchemaVersion));
  }
  if (const auto got = m.at("kind").as_string(); got != kind) {
    fail(path, "kind is '" + std::string(got) + "', expected '" + std::string(kind) + "'");
  }
}

std::vector<ManifestInput> read_inputs(const JsonValue& m) {
  std::vector<ManifestInput> out;
  for (const JsonValue& in : m.at("inputs").elements()) {
    out.push_back({.kind = std::string(in.at("kind").as_string()),
                   .path = std::string(in.at("path").as_string()),
                   .manifest_sha256 = std::string(in.at("manifest_sha256").as_string())});
  }
  return out;
}

std::map<std::string, std::string> read_digests(const JsonValue& object) {
  std::map<std::string, std::string> out;
  for (const auto& [name, digest] : object.members()) out.emplace(name, digest.as_string());
  return out;
}

}  // namespace

std::string manifest_json(const TracesManifest& m, std::string_view created_at,
                          const std::map<std::string, std::string>& files) {
  return text_of_kind("traces", m, created_at, files);
}

ManifestText manifest_text(TracesManifest m) {
  return [m = std::move(m)](std::string_view created_at,
                            const std::map<std::string, std::string>& files) {
    return manifest_json(m, created_at, files);
  };
}

std::string manifest_json(const DecisionsManifest& m, std::string_view created_at,
                          const std::map<std::string, std::string>& files) {
  return text_of_kind("decisions", m, created_at, files);
}

std::string signals_manifest_json(const TracesManifest& m, std::span<const std::string> extractors,
                                  std::string_view created_at,
                                  const std::map<std::string, std::string>& files) {
  return text_of_kind("signals", SignalsFields{m, extractors}, created_at, files);
}

std::string answers_manifest_json(const TracesManifest& m, std::string_view created_at,
                                  const std::map<std::string, std::string>& files) {
  return text_of_kind("answers", m, created_at, files);
}

QuantizedModel read_quantized_model(const std::filesystem::path& dir) {
  const std::filesystem::path path = dir / "manifest.json";
  if (!std::filesystem::exists(path)) fail(path, "missing; a quantized model needs its manifest");
  const JsonDocument doc = JsonDocument::read_file(path);
  const JsonValue m = doc.root();
  check_kind(path, m, "quantized_model");
  QuantizedModel q{.model_id = std::string(m.at("model_id").as_string()),
                   .model_revision = std::string(m.at("model_revision").as_string()),
                   .precision = std::string(m.at("precision").as_string()),
                   .checkpoint_sha256 = {},
                   .manifest_sha256 = sha256_file_hex(path)};
  const JsonValue files = m.at("files");
  for (const auto& [name, digest] : m.at("checkpoint_sha256").members()) {
    if (!files.contains(name) || files.at(name).as_string() != digest.as_string()) {
      fail(path, "checkpoint_sha256 and files disagree on " + std::string(name));
    }
    q.checkpoint_sha256.emplace(name, digest.as_string());
  }
  if (!files.contains("config.json")) fail(path, "does not list config.json");
  for (const auto& [name, digest] : files.members()) {
    const std::filesystem::path file = dir / name;
    if (!std::filesystem::exists(file)) {
      fail(path, "listed file " + std::string(name) + " is missing");
    }
    if (file.extension() == ".safetensors") continue;
    if (sha256_file_hex(file) != digest.as_string()) {
      fail(path, "the SHA-256 of " + std::string(name) + " does not match the manifest");
    }
  }
  return q;
}

std::string utc_timestamp(std::chrono::system_clock::time_point t) {
  const std::time_t seconds = std::chrono::system_clock::to_time_t(t);
  std::tm utc{};
  gmtime_r(&seconds, &utc);
  char text[sizeof "2026-12-20T05:01:02Z"];
  std::strftime(text, sizeof text, "%Y-%m-%dT%H:%M:%SZ", &utc);
  return text;
}

void write_manifest(const std::filesystem::path& dir, const ManifestText& text,
                    std::span<const std::string> files) {
  const std::filesystem::path path = dir / "manifest.json";
  if (std::filesystem::exists(path)) throw std::runtime_error(path.string() + " exists already");
  std::map<std::string, std::string> digests;
  for (const std::string& name : files) digests[name] = sha256_file_hex(dir / name);
  // Written whole, then renamed, so that a reader never sees part of a manifest.
  const std::filesystem::path tmp = std::filesystem::path(path) += ".tmp";
  {
    std::ofstream out(tmp);
    out << text(utc_timestamp(std::chrono::system_clock::now()), digests);
    if (!out.flush()) throw std::runtime_error("cannot write " + tmp.string());
  }
  std::filesystem::rename(tmp, path);
}

void write_manifest(const std::filesystem::path& dir, const TracesManifest& m,
                    std::span<const std::string> files) {
  write_manifest(dir, manifest_text(m), files);
}

void write_manifest(const std::filesystem::path& dir, const DecisionsManifest& m,
                    std::span<const std::string> files) {
  const ManifestText text = [&m](std::string_view created_at,
                                 const std::map<std::string, std::string>& digests) {
    return manifest_json(m, created_at, digests);
  };
  write_manifest(dir, text, files);
}

TracesManifestFile read_traces_manifest(const std::filesystem::path& dir) {
  const std::filesystem::path path = dir / "manifest.json";
  if (!std::filesystem::exists(path)) fail(path, "missing; traces need their manifest");
  const JsonDocument doc = JsonDocument::read_file(path);
  const JsonValue m = doc.root();
  try {
    check_kind(path, m, "traces");
    const auto text = [&](const char* key) { return std::string(m.at(key).as_string()); };
    const JsonValue seeds = m.at("seeds"), sampling = m.at("sampling"), device = m.at("device");
    if (seeds.size() != 1) fail(path, "a traces directory has one seed");
    const TracesManifest traces{
        .nanoinfer_commit = text("nanoinfer_commit"),
        .model_id = text("model_id"),
        .model_revision = text("model_revision"),
        .precision = text("precision"),
        .lm_head_dtype = text("lm_head_dtype"),
        .checkpoint_sha256 = read_digests(m.at("checkpoint_sha256")),
        .benchmark = text("benchmark"),
        .split = text("split"),
        .seed = seeds[0].is_null() ? std::nullopt : std::optional(seeds[0].as_uint64()),
        .sampling = {.temperature = sampling.at("temperature").as_double(),
                     .top_p = sampling.at("top_p").as_double(),
                     .top_k = sampling.at("top_k").as_int64(),
                     .max_new_tokens = sampling.at("max_new_tokens").as_int64()},
        .device = {.name = std::string(device.at("name").as_string()),
                   .driver = std::string(device.at("driver").as_string()),
                   .cuda = std::string(device.at("cuda").as_string()),
                   .sm_count = static_cast<int>(device.at("sm_count").as_int64())},
        .inputs = read_inputs(m)};
    return {.manifest = traces,
            .files = read_digests(m.at("files")),
            .manifest_sha256 = sha256_file_hex(path)};
  } catch (const JsonError& e) {
    fail(path, e.what());
  }
}

SignalsManifest read_signals_manifest(const std::filesystem::path& dir) {
  const std::filesystem::path path = dir / "manifest.json";
  if (!std::filesystem::exists(path)) fail(path, "missing; signals need their manifest");
  const JsonDocument doc = JsonDocument::read_file(path);
  const JsonValue m = doc.root();
  try {
    check_kind(path, m, "signals");
    // Not needed here, but a manifest without them is not one of this kind.
    for (const char* key : {"nanoinfer_commit", "created_at", "lm_head_dtype", "checkpoint_sha256",
                            "sampling", "device"}) {
      (void)m.at(key);
    }
    SignalsManifest s{.model_id = std::string(m.at("model_id").as_string()),
                      .model_revision = std::string(m.at("model_revision").as_string()),
                      .precision = std::string(m.at("precision").as_string()),
                      .benchmark = std::string(m.at("benchmark").as_string()),
                      .split = std::string(m.at("split").as_string()),
                      .seeds = {},
                      .extractors = {},
                      .inputs = read_inputs(m),
                      .files = read_digests(m.at("files")),
                      .manifest_sha256 = sha256_file_hex(path)};
    for (const JsonValue& seed : m.at("seeds").elements()) {
      s.seeds.push_back(seed.is_null() ? std::nullopt : std::optional(seed.as_uint64()));
    }
    for (const JsonValue& name : m.at("extractors").elements()) {
      s.extractors.emplace_back(name.as_string());
    }
    return s;
  } catch (const JsonError& e) {
    fail(path, e.what());
  }
}

}  // namespace nanoinfer::io
