#include "nanoinfer/device.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace nanoinfer {

DeviceInfo query_device(int index) {
  cudaDeviceProp prop{};
  const cudaError_t err = cudaGetDeviceProperties(&prop, index);
  if (err != cudaSuccess) {
    throw std::runtime_error("cudaGetDeviceProperties(" + std::to_string(index) +
                             ") failed: " + cudaGetErrorString(err));
  }
  return DeviceInfo{
      .name = prop.name,
      .cc_major = prop.major,
      .cc_minor = prop.minor,
      .sm_count = prop.multiProcessorCount,
      .total_memory_bytes = prop.totalGlobalMem,
  };
}

}  // namespace nanoinfer
