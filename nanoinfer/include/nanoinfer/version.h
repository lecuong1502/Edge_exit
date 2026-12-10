#pragma once

#include <string_view>

namespace nanoinfer {

// Project version, from CMake's project().
std::string_view version() noexcept;

}  // namespace nanoinfer
