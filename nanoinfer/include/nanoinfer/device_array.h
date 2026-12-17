#pragma once

// Device memory, and error checks for calls into the CUDA runtime.

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace nanoinfer {

// Throws std::runtime_error naming `what` if a CUDA call failed. Also clears CUDA's record of the
// failure, which the next kernel launch would otherwise report as its own.
inline void check_cuda(cudaError_t err, const std::string& what) {
  if (err != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error(what + " failed: " + cudaGetErrorString(err));
  }
}

// Throws std::runtime_error, naming `what` and the sizes, if the current device has less than
// `bytes` free.
void require_free_memory(std::size_t bytes, const std::string& what);

// An owning, uninitialized array in device memory.
template <typename T>
class DeviceArray {
 public:
  DeviceArray() = default;
  explicit DeviceArray(std::size_t n) : n_(n) {
    void* p = nullptr;
    check_cuda(cudaMalloc(&p, bytes()), "cudaMalloc(" + std::to_string(bytes()) + " bytes)");
    data_ = static_cast<T*>(p);
  }
  ~DeviceArray() {
    if (data_ != nullptr) cudaFree(data_);
  }
  DeviceArray(DeviceArray&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), n_(std::exchange(other.n_, 0)) {}
  DeviceArray& operator=(DeviceArray&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(n_, other.n_);
    return *this;
  }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  T* get() { return data_; }
  const T* get() const { return data_; }
  std::size_t size() const { return n_; }
  std::size_t bytes() const { return n_ * sizeof(T); }

 private:
  T* data_ = nullptr;
  std::size_t n_ = 0;
};

}  // namespace nanoinfer
