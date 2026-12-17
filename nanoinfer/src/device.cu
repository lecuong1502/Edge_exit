#include "nanoinfer/device.h"
#include "nanoinfer/device_array.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace nanoinfer {

DeviceInfo query_device(int index) {
  cudaDeviceProp prop{};
  check_cuda(cudaGetDeviceProperties(&prop, index),
             "cudaGetDeviceProperties(" + std::to_string(index) + ")");
  return DeviceInfo{
      .name = prop.name,
      .cc_major = prop.major,
      .cc_minor = prop.minor,
      .sm_count = prop.multiProcessorCount,
      .total_memory_bytes = prop.totalGlobalMem,
  };
}

void require_free_memory(std::size_t bytes, const std::string& what) {
  std::size_t free_bytes = 0, total_bytes = 0;
  check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
  if (bytes > free_bytes) {
    auto mib = [](std::size_t n) { return std::to_string(n >> 20) + " MiB"; };
    throw std::runtime_error(what + " needs " + mib(bytes) + " of device memory, but only " +
                             mib(free_bytes) + " of " + mib(total_bytes) + " is free");
  }
}

}  // namespace nanoinfer
