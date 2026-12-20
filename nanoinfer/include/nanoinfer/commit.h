#pragma once

#include <string_view>

namespace nanoinfer {

// The repository commit this binary was built from, with "-dirty" if the working tree had
// changes then, or "unknown" outside a git checkout. Manifests record it (docs/SPEC.md §6.1).
std::string_view nanoinfer_commit() noexcept;

}  // namespace nanoinfer
