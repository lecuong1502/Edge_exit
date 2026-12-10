#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace nanoinfer {

// Properties of one CUDA device that matter to NanoInfer.
struct DeviceInfo {
  std::string name;
  int cc_major = 0;
  int cc_minor = 0;
  int sm_count = 0;
  std::size_t total_memory_bytes = 0;
};

// Queries device `index` through the CUDA runtime. Throws std::runtime_error on failure.
DeviceInfo query_device(int index);

// Returns why NanoInfer cannot run on `info`, or nullopt if it can.
// NanoInfer runs only on sm_89 (Ada), so that kernels give bitwise-identical results on every
// device it accepts (ADR-0003).
std::optional<std::string> unsupported_reason(const DeviceInfo& info);

// Project version (from CMake's project()), recorded in every manifest.
std::string_view version() noexcept;

}  // namespace nanoinfer
