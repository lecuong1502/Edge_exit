#pragma once

// SHA-256 (FIPS 180-4), for the file hashes that manifests record and check (docs/SPEC.md §6.1).

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace nanoinfer::io {

class Sha256 {
 public:
  Sha256();
  void update(std::span<const std::byte> data);
  void update(std::string_view data) { update(std::as_bytes(std::span(data))); }
  // Returns the digest. The object must not be updated afterwards.
  std::array<std::uint8_t, 32> finish();

 private:
  void compress(const std::uint8_t* block);

  std::array<std::uint32_t, 8> state_;
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t buffered_ = 0;
  std::uint64_t total_bytes_ = 0;
  bool finished_ = false;
};

// Lowercase hex digest of `data`.
std::string sha256_hex(std::span<const std::byte> data);
// Lowercase hex digest of a file's contents. Throws std::runtime_error if it cannot be read.
std::string sha256_file_hex(const std::filesystem::path& path);

}  // namespace nanoinfer::io
