#pragma once

// A read-only memory map of a whole file (POSIX mmap). Move-only; unmaps on destruction.

#include <cstddef>
#include <filesystem>
#include <span>

namespace nanoinfer::io {

class MappedFile {
 public:
  // Throws std::runtime_error naming the file if it cannot be opened or mapped.
  static MappedFile open(const std::filesystem::path& path);

  MappedFile() = default;
  ~MappedFile();
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  // The file's bytes. Empty for an empty file. The address stays the same when moved.
  std::span<const std::byte> bytes() const { return {data_, size_}; }

 private:
  MappedFile(const std::byte* data, std::size_t size) : data_(data), size_(size) {}
  void unmap();

  const std::byte* data_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace nanoinfer::io
