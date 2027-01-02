#pragma once

// Whether one of a list of strings occurs in decoded text, from token IDs alone (docs/SPEC.md §6.2,
// ADR-0006). CUDA-free.

#include <cstdint>
#include <span>

#include "nanoinfer/io/run_spec.h"

namespace nanoinfer::signals {

// Whether one of the table's stop strings occurs in the text of `ids`.
bool stops(const io::StopTable& table, std::span<const std::int32_t> ids);

}  // namespace nanoinfer::signals
