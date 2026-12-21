#pragma once

// Support for kernel tests: device buffers, golden cases, and bitwise comparison.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/io/json.h"
#include "nanoinfer/kernels/bf16.h"
#include "nanoinfer/testing/golden.h"
#include "support/real_model.h"

namespace nanoinfer::test_support {

using kernels::Bf16;

inline void cuda_ok(cudaError_t err) {
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

// An owning device array.
template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t n) : n_(n) {
    cuda_ok(cudaMalloc(&data_, n * sizeof(T)));
    // A recognizable byte pattern, so a kernel that skips an output element is caught.
    cuda_ok(cudaMemset(data_, 0xA5, n * sizeof(T)));
  }
  explicit DeviceBuffer(std::span<const T> host) : DeviceBuffer(host.size()) {
    cuda_ok(cudaMemcpy(data_, host.data(), host.size_bytes(), cudaMemcpyHostToDevice));
  }
  explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(std::span<const T>(host)) {}
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* get() { return static_cast<T*>(data_); }
  const T* get() const { return static_cast<const T*>(data_); }
  std::size_t size() const { return n_; }

  std::vector<T> host() const {
    std::vector<T> out(n_);
    cuda_ok(cudaDeviceSynchronize());
    cuda_ok(cudaMemcpy(out.data(), data_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }

 private:
  void* data_ = nullptr;
  std::size_t n_ = 0;
};

inline std::vector<float> to_floats(const std::vector<Bf16>& v) {
  std::vector<float> out;
  out.reserve(v.size());
  for (Bf16 b : v) out.push_back(kernels::to_float(b));
  return out;
}

// Seeded normal draws rounded to BF16.
inline std::vector<Bf16> random_bf16(std::size_t n, unsigned seed, float scale = 1.0f) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<Bf16> out(n);
  for (Bf16& b : out) b = kernels::to_bf16(dist(gen));
  return out;
}

template <typename T>
std::vector<T> slice(const std::vector<T>& v, std::size_t first, std::size_t count) {
  return std::vector<T>(v.begin() + static_cast<std::ptrdiff_t>(first),
                        v.begin() + static_cast<std::ptrdiff_t>(first + count));
}

template <typename T>
::testing::AssertionResult same_bits(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) {
    return ::testing::AssertionFailure() << "sizes differ: " << a.size() << " vs " << b.size();
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
      return ::testing::AssertionFailure() << "bits differ first at element " << i;
    }
  }
  return ::testing::AssertionSuccess();
}

// The name of a test instance for a precision: gtest allows no '-' in it.
inline std::string precision_name(const ::testing::TestParamInfo<const char*>& info) {
  std::string name = info.param;
  std::replace(name.begin(), name.end(), '-', '_');
  return name;
}

// A real model at one precision.
struct ModelCase {
  const RealModel* model;
  const char* precision;
};
inline void PrintTo(const ModelCase& c, std::ostream* os) {
  *os << c.model->name << " " << c.precision;
}
// Every main-matrix model at each of `precisions`.
inline std::vector<ModelCase> main_matrix_at(std::initializer_list<const char*> precisions) {
  std::vector<ModelCase> cases;
  for (const RealModel* model : kMainMatrix) {
    for (const char* p : precisions) cases.push_back({model, p});
  }
  return cases;
}
inline std::string case_name(const ::testing::TestParamInfo<ModelCase>& info) {
  return model_name({info.param.model, info.index}) + "_" +
         precision_name({info.param.precision, info.index});
}

// T1 fixture: reads op cases of the real golden set (docs/SPEC.md §6.8); skips without one.
class GoldenKernel : public ::testing::Test {
 protected:
  void SetUp() override { open_golden(kR1Distill); }

  // Reads the golden set of `model` at `precision`; skips the test if there is none.
  void open_golden(const RealModel& model, const std::string& precision = "bf16") {
    dir_ = golden_dir(model, precision);
    if (!std::filesystem::exists(dir_ / "index.json")) {
      GTEST_SKIP() << "no golden set at " << dir_
                   << "; run: uv run --group ml python -m edgeexit.oracle"
                   << (precision == "bf16" ? "" : " --quantized <dir>") << " (docs/SPEC.md §6.8)";
    }
    index_ = io::JsonDocument::read_file(dir_ / "index.json");
  }

  testing::GoldenTensor load(const std::string& rel) const {
    return testing::read_golden(dir_ / (rel + ".bin"));
  }
  static std::vector<Bf16> bf16(const testing::GoldenTensor& t) {
    if (t.dtype != testing::GoldenDtype::kBF16) throw std::runtime_error("not a BF16 tensor");
    std::vector<Bf16> out(t.bytes.size() / sizeof(Bf16));
    std::memcpy(out.data(), t.bytes.data(), t.bytes.size());
    return out;
  }
  static std::vector<std::int32_t> i32(const testing::GoldenTensor& t) {
    std::vector<std::int32_t> out;
    for (std::int64_t v : t.to_int64()) out.push_back(static_cast<std::int32_t>(v));
    return out;
  }
  io::JsonValue index() const { return index_->root(); }
  // A scalar attribute of an op case, such as "eps".
  double attr(std::string_view case_name, std::string_view key) const {
    for (const io::JsonValue& c : index().at("cases").elements()) {
      if (c.at("name").as_string() == case_name) return c.at("attrs").at(key).as_double();
    }
    throw std::runtime_error("no golden case " + std::string(case_name));
  }

  static void expect_close(const testing::GoldenTensor& want, const std::vector<float>& got) {
    const testing::CloseResult r = testing::check_close(want, got);
    EXPECT_TRUE(r.ok) << r.num_bad << " mismatches, first at " << r.first_bad_index
                      << "; max abs err " << r.max_abs_err << " (atol " << want.atol
                      << "), mean abs err " << r.mean_abs_err << " (mean_atol " << want.mean_atol
                      << ")";
    std::cout << "  max abs err " << r.max_abs_err << " (atol " << want.atol << "), mean "
              << r.mean_abs_err << " (mean_atol " << want.mean_atol << ")\n";
  }
  static void expect_close(const testing::GoldenTensor& want, const std::vector<Bf16>& got) {
    expect_close(want, to_floats(got));
  }

 private:
  std::filesystem::path dir_;
  std::optional<io::JsonDocument> index_;
};

}  // namespace nanoinfer::test_support
