#include "nanoinfer/testing/golden.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>

namespace nanoinfer::testing {
namespace {

static_assert(std::endian::native == std::endian::little,
              "golden files are little-endian; a big-endian host would need byte swaps");

constexpr char kMagic[4] = {'E', 'E', 'G', 'T'};
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::size_t kFixedHeaderBytes = 48;
constexpr std::uint32_t kMaxNdim = 8;

template <typename T>
T load(const std::vector<std::byte>& raw, std::size_t offset) {
  T value;
  std::memcpy(&value, raw.data() + offset, sizeof(T));
  return value;
}

std::size_t itemsize_of(GoldenDtype dtype) {
  switch (dtype) {
    case GoldenDtype::kF32:
    case GoldenDtype::kI32:
      return 4;
    case GoldenDtype::kBF16:
      return 2;
    case GoldenDtype::kI64:
      return 8;
  }
  throw GoldenFormatError("unknown golden dtype");
}

}  // namespace

std::int64_t GoldenTensor::numel() const {
  std::int64_t n = 1;
  for (std::int64_t d : shape) n *= d;
  return n;
}

std::size_t GoldenTensor::itemsize() const { return itemsize_of(dtype); }

std::vector<float> GoldenTensor::to_float() const {
  const auto n = static_cast<std::size_t>(numel());
  std::vector<float> out(n);
  if (dtype == GoldenDtype::kF32) {
    std::memcpy(out.data(), bytes.data(), n * sizeof(float));
  } else if (dtype == GoldenDtype::kBF16) {
    for (std::size_t i = 0; i < n; ++i) {
      std::uint32_t widened = std::uint32_t{load<std::uint16_t>(bytes, 2 * i)} << 16;
      out[i] = std::bit_cast<float>(widened);
    }
  } else {
    throw GoldenFormatError("to_float() needs an F32 or BF16 tensor");
  }
  return out;
}

std::vector<std::int64_t> GoldenTensor::to_int64() const {
  const auto n = static_cast<std::size_t>(numel());
  std::vector<std::int64_t> out(n);
  if (dtype == GoldenDtype::kI32) {
    for (std::size_t i = 0; i < n; ++i) out[i] = load<std::int32_t>(bytes, 4 * i);
  } else if (dtype == GoldenDtype::kI64) {
    std::memcpy(out.data(), bytes.data(), n * sizeof(std::int64_t));
  } else {
    throw GoldenFormatError("to_int64() needs an I32 or I64 tensor");
  }
  return out;
}

GoldenTensor read_golden(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw GoldenFormatError("cannot open golden file " + path.string());
  std::vector<char> chars{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  std::vector<std::byte> raw(chars.size());
  std::memcpy(raw.data(), chars.data(), chars.size());

  const std::string where = " in " + path.string();
  if (raw.size() < kFixedHeaderBytes)
    throw GoldenFormatError("file too short for a header" + where);
  if (std::memcmp(raw.data(), kMagic, sizeof(kMagic)) != 0) {
    throw GoldenFormatError("bad magic" + where);
  }
  if (load<std::uint32_t>(raw, 4) != kFormatVersion) {
    throw GoldenFormatError("unsupported format version" + where);
  }
  const auto dtype_code = load<std::uint32_t>(raw, 8);
  if (dtype_code < static_cast<std::uint32_t>(GoldenDtype::kF32) ||
      dtype_code > static_cast<std::uint32_t>(GoldenDtype::kI64)) {
    throw GoldenFormatError("unknown dtype code" + where);
  }
  const auto ndim = load<std::uint32_t>(raw, 12);
  if (ndim > kMaxNdim) throw GoldenFormatError("ndim exceeds " + std::to_string(kMaxNdim) + where);
  const auto role_code = load<std::uint32_t>(raw, 16);
  if (role_code > static_cast<std::uint32_t>(GoldenRole::kExpected)) {
    throw GoldenFormatError("unknown role" + where);
  }

  GoldenTensor t;
  t.dtype = static_cast<GoldenDtype>(dtype_code);
  t.role = static_cast<GoldenRole>(role_code);
  t.atol = load<double>(raw, 24);
  t.rtol = load<double>(raw, 32);
  t.mean_atol = load<double>(raw, 40);

  const std::size_t dims_end = kFixedHeaderBytes + 8 * std::size_t{ndim};
  if (raw.size() < dims_end) throw GoldenFormatError("file too short for its dims" + where);
  std::size_t numel = 1;
  for (std::uint32_t i = 0; i < ndim; ++i) {
    const auto d = load<std::uint64_t>(raw, kFixedHeaderBytes + 8 * i);
    if (d > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      throw GoldenFormatError("dimension too large" + where);
    }
    t.shape.push_back(static_cast<std::int64_t>(d));
    numel *= static_cast<std::size_t>(d);
  }
  if (raw.size() != dims_end + numel * t.itemsize()) {
    throw GoldenFormatError("file size disagrees with header" + where);
  }
  t.bytes.assign(raw.begin() + static_cast<std::ptrdiff_t>(dims_end), raw.end());
  return t;
}

CloseResult check_close(const GoldenTensor& expected, std::span<const float> actual) {
  if (expected.role != GoldenRole::kExpected) {
    throw GoldenFormatError("check_close() needs an expected-output tensor");
  }
  const std::vector<float> want = expected.to_float();
  if (want.size() != actual.size()) {
    throw GoldenFormatError("check_close(): expected " + std::to_string(want.size()) +
                            " elements, got " + std::to_string(actual.size()));
  }
  CloseResult r;
  constexpr double kInf = std::numeric_limits<double>::infinity();
  double sum_abs_err = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = want[i];
    const double err = std::fabs(double{actual[i]} - e);
    if (std::isnan(err)) {
      r.max_abs_err = kInf;
      sum_abs_err = kInf;
    } else {
      r.max_abs_err = std::max(r.max_abs_err, err);
      sum_abs_err += err;
    }
    if (!(err <= expected.atol + expected.rtol * std::fabs(e))) {  // false for NaN
      if (r.num_bad == 0) r.first_bad_index = static_cast<std::int64_t>(i);
      ++r.num_bad;
    }
  }
  r.mean_abs_err = want.empty() ? 0.0 : sum_abs_err / static_cast<double>(want.size());
  r.mean_ok = r.mean_abs_err <= expected.mean_atol;
  r.ok = r.num_bad == 0 && r.mean_ok;
  return r;
}

}  // namespace nanoinfer::testing
