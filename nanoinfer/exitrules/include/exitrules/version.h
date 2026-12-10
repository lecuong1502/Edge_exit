#pragma once

#include <string_view>

namespace exitrules {

// Project version, from CMake's project().
std::string_view version() noexcept;

}  // namespace exitrules
