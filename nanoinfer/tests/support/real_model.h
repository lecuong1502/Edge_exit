#pragma once

// Locates the real R1-Distill-Qwen-1.5B weights and golden set for tests that use them. Both
// live outside the repository (HF cache, git-ignored data/), so these tests skip when they are
// absent, as on CI.
//
//   EDGEEXIT_GOLDEN_DIR  golden set (default: data/golden/deepseek-ai--DeepSeek-R1-Distill-...)
//   EDGEEXIT_MODEL_DIR   model directory (default: the HF cache snapshot at the golden set's
//                        model_id and model_revision)

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>

#include "nanoinfer/io/json.h"

namespace nanoinfer::test_support {

inline std::filesystem::path golden_dir() {
  const char* env = std::getenv("EDGEEXIT_GOLDEN_DIR");
  return env != nullptr && *env != '\0' ? std::filesystem::path(env)
                                        : std::filesystem::path(EDGEEXIT_DEFAULT_GOLDEN_DIR);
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

}  // namespace nanoinfer::test_support
