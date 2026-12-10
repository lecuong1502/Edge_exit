#include "nanoinfer/device.h"

namespace nanoinfer {

std::string arch_name(const DeviceInfo& info) {
  return "sm_" + std::to_string(info.cc_major) + std::to_string(info.cc_minor);
}

std::optional<std::string> unsupported_reason(const DeviceInfo& info) {
  if (arch_name(info) == "sm_89") {
    return std::nullopt;
  }
  return "device '" + info.name + "' is " + arch_name(info) +
         "; NanoInfer supports sm_89 only, to keep results bitwise identical across devices "
         "(ADR-0003)";
}

}  // namespace nanoinfer
