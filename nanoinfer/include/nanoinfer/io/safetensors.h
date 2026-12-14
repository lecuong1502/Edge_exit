#pragma once

// Reader for safetensors weight files, mapped with mmap (docs/SPEC.md §4.6).
//
// Format: an 8-byte little-endian header length N, N bytes of JSON header, then the data
// section. The header maps each tensor name to {dtype, shape, data_offsets}, where the offsets
// are relative to the start of the data section. "__metadata__" maps strings to strings.
//
// The reader is strict, like the reference implementation (huggingface/safetensors): tensors
// must tile the data section exactly, with no gaps, no overlap, and no trailing bytes. It also
// refuses keys it does not know, so a format change cannot be silently misread.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/io/mapped_file.h"

namespace nanoinfer::io {

class SafetensorsError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class DType : std::uint8_t {
  kBool,
  kU8,
  kI8,
  kF8E5M2,
  kF8E4M3,
  kI16,
  kU16,
  kF16,
  kBF16,
  kI32,
  kU32,
  kF32,
  kF64,
  kI64,
  kU64,
};

// The safetensors name, such as "BF16" or "F8_E4M3".
std::string_view dtype_name(DType dtype);
// Bytes per element.
std::size_t dtype_size(DType dtype);
// Parses a safetensors dtype name; nullopt if unknown.
std::optional<DType> parse_dtype(std::string_view name);

// One tensor inside a mapped file. `data` points into the mapping: it is valid while the file
// that owns it lives, and may be unaligned.
struct TensorView {
  std::string name;
  DType dtype = DType::kU8;
  std::vector<std::int64_t> shape;  // Outermost first; empty for a scalar.
  std::span<const std::byte> data;  // Row-major, little-endian.

  std::int64_t numel() const;
};

// One mapped safetensors file. Move-only; tensor views stay valid across a move.
class SafetensorsFile {
 public:
  // Maps and validates `path`. Throws SafetensorsError naming the file and the problem.
  static SafetensorsFile open(const std::filesystem::path& path);
  // Validates bytes already in memory (for tests); `label` names them in errors. The bytes
  // must outlive the returned object.
  static SafetensorsFile parse(std::span<const std::byte> bytes, std::string label);

  const std::filesystem::path& path() const { return path_; }
  // Tensors sorted by name.
  const std::vector<TensorView>& tensors() const { return tensors_; }
  const TensorView* find(std::string_view name) const;
  const TensorView& at(std::string_view name) const;  // Throws SafetensorsError if missing.
  const std::map<std::string, std::string>& metadata() const { return metadata_; }

 private:
  SafetensorsFile() = default;

  std::filesystem::path path_;
  MappedFile map_;
  std::vector<TensorView> tensors_;
  std::map<std::string, std::string> metadata_;
};

// All weight files of one model directory, looked up by tensor name.
//
// If the directory holds model.safetensors, that is the only file read. Otherwise it must hold
// model.safetensors.index.json, whose "weight_map" names the shard of every tensor; each shard
// must hold exactly the tensors the index assigns to it. This is the order transformers uses.
class WeightSet {
 public:
  // Throws SafetensorsError (or JsonError for a malformed index) naming the problem.
  static WeightSet open(const std::filesystem::path& model_dir);

  const std::vector<SafetensorsFile>& files() const { return files_; }
  const TensorView* find(std::string_view name) const;
  const TensorView& at(std::string_view name) const;  // Throws SafetensorsError if missing.
  // Every tensor name, sorted.
  std::vector<std::string_view> names() const;

 private:
  std::vector<SafetensorsFile> files_;
  std::map<std::string, const TensorView*, std::less<>> by_name_;
};

}  // namespace nanoinfer::io
