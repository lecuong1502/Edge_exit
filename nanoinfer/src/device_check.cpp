#include "nanoinfer/device.h"

namespace nanoinfer {

std::optional<std::string> unsupported_reason(const DeviceInfo& info) {
  if (info.cc_major == 8 && info.cc_minor == 9) {
    return std::nullopt;
  }
  return "device '" + info.name + "' is sm_" + std::to_string(info.cc_major) +
         std::to_string(info.cc_minor) +
         "; NanoInfer supports sm_89 only, to keep results bitwise identical across devices "
         "(ADR-0003)";
}

std::string_view version() noexcept { return EDGEEXIT_VERSION; }

}  // namespace nanoinfer
