#include "nanoinfer/io/manifest.h"

#include <ctime>
#include <fstream>
#include <stdexcept>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"

namespace nanoinfer::io {

namespace {

constexpr std::int64_t kSchemaVersion = 1;

// Every field of `m`, as members of the open object.
void write_fields(JsonWriter& w, const TracesManifest& m) {
  w.key("nanoinfer_commit").value(m.nanoinfer_commit);
  w.key("model_id").value(m.model_id).key("model_revision").value(m.model_revision);
  w.key("precision").value(m.precision).key("lm_head_dtype").value(m.lm_head_dtype);
  w.key("checkpoint_sha256").begin_object();
  for (const auto& [name, digest] : m.checkpoint_sha256) w.key(name).value(digest);
  w.end_object();
  w.key("benchmark").value(m.benchmark).key("split").value(m.split);
  w.key("seeds").begin_array();
  if (m.seed) {
    w.value(*m.seed);
  } else {
    w.null();
  }
  w.end_array();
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
  w.key("inputs").begin_array();
  for (const ManifestInput& in : m.inputs) {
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

}  // namespace

std::string manifest_json(const TracesManifest& m, std::string_view created_at,
                          const std::map<std::string, std::string>& files) {
  JsonWriter w;
  w.begin_object().key("schema_version").value(kSchemaVersion).key("kind").value("traces");
  w.key("created_at").value(created_at);
  write_fields(w, m);
  w.key("files").begin_object();
  for (const auto& [name, digest] : files) w.key(name).value(digest);
  w.end_object().end_object();
  return w.finish(/*pretty=*/true) + "\n";
}

QuantizedModel read_quantized_model(const std::filesystem::path& dir) {
  const std::filesystem::path path = dir / "manifest.json";
  auto fail = [&](const std::string& what) {
    throw std::runtime_error(path.string() + ": " + what);
  };
  if (!std::filesystem::exists(path)) fail("missing; a quantized model needs its manifest");
  const JsonDocument doc = JsonDocument::read_file(path);
  const JsonValue m = doc.root();
  if (const auto v = m.at("schema_version").as_int64(); v != kSchemaVersion) {
    fail("schema_version " + std::to_string(v) + ", this reader supports " +
         std::to_string(kSchemaVersion));
  }
  if (const auto kind = m.at("kind").as_string(); kind != "quantized_model") {
    fail("kind is '" + std::string(kind) + "', expected 'quantized_model'");
  }
  QuantizedModel q{.model_id = std::string(m.at("model_id").as_string()),
                   .model_revision = std::string(m.at("model_revision").as_string()),
                   .precision = std::string(m.at("precision").as_string()),
                   .checkpoint_sha256 = {},
                   .manifest_sha256 = sha256_file_hex(path)};
  const JsonValue files = m.at("files");
  for (const auto& [name, digest] : m.at("checkpoint_sha256").members()) {
    if (!files.contains(name) || files.at(name).as_string() != digest.as_string()) {
      fail("checkpoint_sha256 and files disagree on " + std::string(name));
    }
    q.checkpoint_sha256.emplace(name, digest.as_string());
  }
  if (!files.contains("config.json")) fail("does not list config.json");
  for (const auto& [name, digest] : files.members()) {
    const std::filesystem::path file = dir / name;
    if (!std::filesystem::exists(file)) {
      fail("listed file " + std::string(name) + " is missing");
    }
    if (file.extension() == ".safetensors") continue;
    if (sha256_file_hex(file) != digest.as_string()) {
      fail("the SHA-256 of " + std::string(name) + " does not match the manifest");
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

void write_manifest(const std::filesystem::path& dir, const TracesManifest& m,
                    std::span<const std::string> files) {
  const std::filesystem::path path = dir / "manifest.json";
  if (std::filesystem::exists(path)) throw std::runtime_error(path.string() + " exists already");
  std::map<std::string, std::string> digests;
  for (const std::string& name : files) digests[name] = sha256_file_hex(dir / name);
  // Written whole, then renamed, so that a reader never sees part of a manifest.
  const std::filesystem::path tmp = std::filesystem::path(path) += ".tmp";
  {
    std::ofstream out(tmp);
    out << manifest_json(m, utc_timestamp(std::chrono::system_clock::now()), digests);
    if (!out.flush()) throw std::runtime_error("cannot write " + tmp.string());
  }
  std::filesystem::rename(tmp, path);
}

}  // namespace nanoinfer::io
