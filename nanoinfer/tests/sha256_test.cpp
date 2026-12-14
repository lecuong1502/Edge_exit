#include "nanoinfer/io/sha256.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>

#include "nanoinfer/io/mapped_file.h"

namespace {

using nanoinfer::io::MappedFile;
using nanoinfer::io::Sha256;
using nanoinfer::io::sha256_file_hex;
using nanoinfer::io::sha256_hex;

std::string hex(std::string_view s) { return sha256_hex(std::as_bytes(std::span(s))); }

// Test vectors from NIST FIPS 180-4 examples (SHA256.pdf, CSRC "Example Values").
TEST(Sha256, MatchesNistVectors) {
  EXPECT_EQ(hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  EXPECT_EQ(hex(std::string(1000000, 'a')),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(Sha256, ChunkedUpdatesEqualOneShot) {
  std::string data;
  for (int i = 0; i < 1000; ++i) data += static_cast<char>(i * 31 + 7);
  const std::string expected = hex(data);
  // Chunk sizes around the 64-byte block and the 56-byte padding boundary.
  for (std::size_t chunk : {1u, 3u, 55u, 56u, 63u, 64u, 65u, 127u, 999u}) {
    Sha256 h;
    for (std::size_t i = 0; i < data.size(); i += chunk) {
      h.update(std::string_view(data).substr(i, chunk));
    }
    const auto d = h.finish();
    std::string got;
    for (auto b : d) {
      static constexpr char kHex[] = "0123456789abcdef";
      got += kHex[b >> 4];
      got += kHex[b & 15];
    }
    EXPECT_EQ(got, expected) << "chunk " << chunk;
  }
}

TEST(Sha256, UpdateAfterFinishThrows) {
  Sha256 h;
  (void)h.finish();
  EXPECT_THROW(h.update("x"), std::logic_error);
}

class FileTest : public ::testing::Test {
 protected:
  std::filesystem::path write(const std::string& name, const std::string& content) {
    const auto dir = std::filesystem::path(::testing::TempDir()) / "sha256_test";
    std::filesystem::create_directories(dir);
    const auto p = dir / name;
    std::ofstream(p, std::ios::binary) << content;
    return p;
  }
};

TEST_F(FileTest, HashesAFile) {
  EXPECT_EQ(sha256_file_hex(write("abc.bin", "abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(sha256_file_hex(write("empty.bin", "")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

TEST_F(FileTest, MissingFileThrowsNamingIt) {
  try {
    (void)sha256_file_hex("/nonexistent/weights.safetensors");
    FAIL();
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("weights.safetensors"), std::string::npos);
  }
}

TEST_F(FileTest, MappedFileExposesTheBytesAndSurvivesAMove) {
  auto m = MappedFile::open(write("map.bin", "hello"));
  ASSERT_EQ(m.bytes().size(), 5u);
  const std::byte* addr = m.bytes().data();
  MappedFile moved = std::move(m);
  EXPECT_EQ(moved.bytes().data(), addr);
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(addr), 5), "hello");
  EXPECT_TRUE(m.bytes().empty());  // NOLINT(bugprone-use-after-move): moved-from is empty.
}

TEST_F(FileTest, MappedFileHandlesAnEmptyFile) {
  EXPECT_TRUE(MappedFile::open(write("empty2.bin", "")).bytes().empty());
}

TEST_F(FileTest, MappedFileRefusesADirectory) {
  EXPECT_THROW(MappedFile::open(::testing::TempDir()), std::runtime_error);
}

}  // namespace
