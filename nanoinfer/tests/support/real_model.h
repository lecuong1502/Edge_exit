#pragma once

// Locates the real R1-Distill-Qwen-1.5B weights and golden set for tests that use them. Both
// live outside the repository (HF cache, git-ignored data/), so these tests skip when they are
// absent, as on CI.
//
//   EDGEEXIT_GOLDEN_DIR  golden set (default: data/golden/deepseek-ai--DeepSeek-R1-Distill-...)
//   EDGEEXIT_MODEL_DIR   model directory (default: the HF cache snapshot at the golden set's
//                        model_id and model_revision)
//   EDGEEXIT_QUANTIZED_DIR  its quantized models, one directory per precision (default:
//                        data/quantized/r1-distill-qwen-1.5b)
//
// The golden set of precision p is at <golden set>--p, and its model at <quantized models>/p.

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"

namespace nanoinfer::test_support {

inline std::filesystem::path golden_dir() {
  const char* env = std::getenv("EDGEEXIT_GOLDEN_DIR");
  return env != nullptr && *env != '\0' ? std::filesystem::path(env)
                                        : std::filesystem::path(EDGEEXIT_DEFAULT_GOLDEN_DIR);
}

// The golden set of a precision (docs/SPEC.md §4.2, §6.8).
inline std::filesystem::path golden_dir(const std::string& precision) {
  std::filesystem::path dir = golden_dir();
  if (precision != "bf16") dir += "--" + precision;
  return dir;
}

inline std::string env_or(const char* name, const std::string& fallback) {
  const char* v = std::getenv(name);
  return v != nullptr && *v != '\0' ? std::string(v) : fallback;
}

// The Hugging Face hub cache, resolved as huggingface_hub does.
inline std::filesystem::path hf_hub_cache() {
  if (const char* v = std::getenv("HF_HUB_CACHE"); v != nullptr && *v != '\0') return v;
  if (const char* v = std::getenv("HF_HOME"); v != nullptr && *v != '\0') {
    return std::filesystem::path(v) / "hub";
  }
  const std::string xdg = env_or("XDG_CACHE_HOME", env_or("HOME", "") + "/.cache");
  return std::filesystem::path(xdg) / "huggingface" / "hub";
}

// The model directory for the golden set's model, or nullopt if it is not on disk.
inline std::optional<std::filesystem::path> real_model_dir(const io::JsonValue& golden_index) {
  std::filesystem::path dir;
  if (const char* v = std::getenv("EDGEEXIT_MODEL_DIR"); v != nullptr && *v != '\0') {
    dir = v;
  } else {
    std::string repo(golden_index.at("model_id").as_string());
    const auto slash = repo.find('/');
    if (slash != std::string::npos) repo.replace(slash, 1, "--");
    dir = hf_hub_cache() / ("models--" + repo) / "snapshots" /
          std::string(golden_index.at("model_revision").as_string());
  }
  if (!std::filesystem::exists(dir / "config.json")) return std::nullopt;
  return dir;
}

// The quantized model that a golden set of a precision other than bf16 was made from, or nullopt if
// it is not on disk. Throws if the model there is another build than the golden set's.
inline std::optional<std::filesystem::path> quantized_model_dir(const io::JsonValue& golden_index) {
  const std::filesystem::path dir =
      std::filesystem::path(env_or("EDGEEXIT_QUANTIZED_DIR", EDGEEXIT_DEFAULT_QUANTIZED_DIR)) /
      std::string(golden_index.at("precision").as_string());
  if (!std::filesystem::exists(dir / "manifest.json")) return std::nullopt;
  if (io::sha256_file_hex(dir / "manifest.json") !=
      golden_index.at("manifest_sha256").as_string()) {
    throw std::runtime_error("the golden set was made from another build than " + dir.string());
  }
  return dir;
}

}  // namespace nanoinfer::test_support
