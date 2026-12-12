#pragma once

// Reader for golden tensor files written by edgeexit.oracle (docs/SPEC.md §6.8).
//
// Golden files are test inputs only: the engine itself never reads them, and they never sit on
// a measured path (ADR-0002). Each file holds one tensor behind a fixed little-endian header, so
// tests can read it without parsing the JSON index.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <vector>

namespace nanoinfer::testing {

enum class GoldenDtype : std::uint32_t { kF32 = 1, kBF16 = 2, kI32 = 3, kI64 = 4 };

enum class GoldenRole : std::uint32_t { kInput = 0, kParam = 1, kExpected = 2 };

class GoldenFormatError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct GoldenTensor {
  GoldenDtype dtype = GoldenDtype::kF32;
  GoldenRole role = GoldenRole::kInput;
  double atol = 0.0;  // Tolerances are nonzero only for expected outputs.
  double rtol = 0.0;
  double mean_atol = 0.0;
  std::vector<std::int64_t> shape;  // Outermost first; empty for a scalar.
  std::vector<std::byte> bytes;     // Row-major little-endian payload (raw bits for BF16).

  std::int64_t numel() const;
  std::size_t itemsize() const;
  // Values as float: exact for F32 and BF16. Throws GoldenFormatError for integer dtypes.
  std::vector<float> to_float() const;
  // Values as int64: for I32 and I64. Throws GoldenFormatError for floating dtypes.
  std::vector<std::int64_t> to_int64() const;
};

// Reads and validates one golden file. Throws GoldenFormatError if the file is missing, has a
// bad magic, version, dtype, role, or ndim, or its size disagrees with its header.
GoldenTensor read_golden(const std::filesystem::path& path);

struct CloseResult {
  bool ok = true;       // num_bad == 0 && mean_ok
  bool mean_ok = true;  // mean_abs_err <= mean_atol
  std::int64_t num_bad = 0;
  std::int64_t first_bad_index = -1;  // Row-major index of the first mismatch, or -1.
  double max_abs_err = 0.0;           // Infinite if any element is NaN on either side.
  double mean_abs_err = 0.0;          // Infinite if any element is NaN on either side.
};

// Compares `actual` with an expected-output tensor. Every element must satisfy
// |actual - expected| <= atol + rtol * |expected|, and the mean of |actual - expected| must be
// <= mean_atol. A NaN on either side never matches.
// Throws GoldenFormatError if `expected` is not an expected output, is not F32 or BF16, or has a
// different number of elements than `actual`.
CloseResult check_close(const GoldenTensor& expected, std::span<const float> actual);

}  // namespace nanoinfer::testing
