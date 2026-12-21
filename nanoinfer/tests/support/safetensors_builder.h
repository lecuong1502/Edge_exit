#pragma once

// Builds safetensors files for tests: valid ones from a tensor list, or broken ones from a raw
// header. Header layout follows huggingface/safetensors: u64 little-endian length, JSON padded
// with spaces to a multiple of 8, then the data section.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "nanoinfer/io/json.h"

namespace nanoinfer::test_support {

struct FakeTensor {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::string data;  // Raw bytes.
};

// A file from a raw header and data section; the header is padded to a multiple of 8.
inline std::string safetensors_raw(std::string header, const std::string& data) {
  while (header.size() % 8 != 0) header += ' ';
  std::string out(8, '\0');
  const std::uint64_t n = header.size();
  for (int i = 0; i < 8; ++i) out[i] = static_cast<char>((n >> (8 * i)) & 0xff);
  return out + header + data;
}

// A valid file: tensors laid out back to back in the order given.
inline std::string safetensors_bytes(const std::vector<FakeTensor>& tensors,
                                     const std::map<std::string, std::string>& metadata = {}) {
  io::JsonWriter w;
  w.begin_object();
  if (!metadata.empty()) {
    w.key("__metadata__").begin_object();
    for (const auto& [k, v] : metadata) w.key(k).value(v);
    w.end_object();
  }
  std::string data;
  for (const auto& t : tensors) {
    const std::vector<std::int64_t> offsets = {
        static_cast<std::int64_t>(data.size()),
        static_cast<std::int64_t>(data.size() + t.data.size())};
    w.key(t.name).begin_object().key("dtype").value(t.dtype).key("shape").array(t.shape);
    w.key("data_offsets").array(offsets).end_object();
    data += t.data;
  }
  w.end_object();
  return safetensors_raw(w.finish(), data);
}

// `n` bytes counting up from `seed`, so that every tensor's bytes differ.
inline std::string pattern_bytes(std::size_t n, unsigned seed = 1) {
  std::string s(n, '\0');
  for (std::size_t i = 0; i < n; ++i) s[i] = static_cast<char>((seed * 131 + i * 7) & 0xff);
  return s;
}

inline void write_file(const std::filesystem::path& path, const std::string& bytes) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << bytes;
}

// A fresh empty directory under the test temp dir, for the running test only: ctest -j runs tests
// in several processes at once.
inline std::filesystem::path fresh_dir(const std::string& name) {
  std::string test = "no_test";
  if (const auto* info = ::testing::UnitTest::GetInstance()->current_test_info()) {
    test = std::string(info->test_suite_name()) + "." + info->name();
    std::replace(test.begin(), test.end(), '/', '_');
  }
  const auto dir = std::filesystem::path(::testing::TempDir()) / "nanoinfer_tests" / test / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

}  // namespace nanoinfer::test_support
