#pragma once

// Locates the main-matrix models (ADR-0007), their quantized models, and their golden sets, for
// tests that use them. All live outside the repository (HF cache, git-ignored data/), so these
// tests skip when they are absent, as on CI.
//
//   golden sets       <data>/golden/<org>--<name>, and with "--<precision>" added if quantized
//   quantized models  <data>/quantized/<model>/<precision>
//   BF16 models       the HF cache snapshot at the golden set's model_id and model_revision
//
// <data> is the repository's data/, or EDGEEXIT_DATA_DIR if that is set in the environment.

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"

namespace nanoinfer::test_support {

inline std::string env_or(const char* name, const std::string& fallback) {
  const char* v = std::getenv(name);
  return v != nullptr && *v != '\0' ? std::string(v) : fallback;
}

struct RealModel {
  const char* name;    // As in configs/models/, and under data/quantized/.
  const char* golden;  // The name of its BF16 golden set.
};
inline constexpr RealModel kR1Distill{"r1-distill-qwen-1.5b",
                                      "deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B"};
inline constexpr RealModel kNemotron{"openreasoning-nemotron-1.5b",
                                     "nvidia--OpenReasoning-Nemotron-1.5B"};
inline constexpr RealModel kQwen3{"qwen3-1.7b", "Qwen--Qwen3-1.7B"};
inline constexpr std::array<const RealModel*, 3> kMainMatrix{&kR1Distill, &kNemotron, &kQwen3};

// The name of a test instance for a model: gtest allows only letters, digits, and '_' in it.
inline std::string model_name(const ::testing::TestParamInfo<const RealModel*>& info) {
  std::string name = info.param->name;
  for (char& c : name) {
    if (c == '-' || c == '.') c = '_';
  }
  return name;
}

inline std::filesystem::path data_dir() {
  return env_or("EDGEEXIT_DATA_DIR", EDGEEXIT_DEFAULT_DATA_DIR);
}

// The golden set of a model at a precision (docs/SPEC.md §4.2, §6.8).
inline std::filesystem::path golden_dir(const RealModel& model,
                                        const std::string& precision = "bf16") {
  std::filesystem::path dir = data_dir() / "golden" / model.golden;
  if (precision != "bf16") dir += "--" + precision;
  return dir;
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
  std::string repo(golden_index.at("model_id").as_string());
  const auto slash = repo.find('/');
  if (slash != std::string::npos) repo.replace(slash, 1, "--");
  const std::filesystem::path dir = hf_hub_cache() / ("models--" + repo) / "snapshots" /
                                    std::string(golden_index.at("model_revision").as_string());
  if (!std::filesystem::exists(dir / "config.json")) return std::nullopt;
  return dir;
}

// The quantized model that a golden set of a precision other than bf16 was made from, or nullopt if
// it is not on disk. Throws if the model there is another build than the golden set's.
inline std::optional<std::filesystem::path> quantized_model_dir(const RealModel& model,
                                                                const io::JsonValue& golden_index) {
  const std::filesystem::path dir =
      data_dir() / "quantized" / model.name / std::string(golden_index.at("precision").as_string());
  if (!std::filesystem::exists(dir / "manifest.json")) return std::nullopt;
  if (io::sha256_file_hex(dir / "manifest.json") !=
      golden_index.at("manifest_sha256").as_string()) {
    throw std::runtime_error("the golden set was made from another build than " + dir.string());
  }
  return dir;
}

}  // namespace nanoinfer::test_support
