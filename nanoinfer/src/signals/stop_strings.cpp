#include "nanoinfer/signals/stop_strings.h"

namespace nanoinfer::signals {

bool stops(const io::StopTable& table, std::span<const std::int32_t> ids) {
  std::int32_t state = 0;
  for (const std::int32_t id : ids) {
    const auto row = table.next.find(id);
    state = row == table.next.end() ? 0 : row->second[static_cast<std::size_t>(state)];
    if (state < 0) return true;
  }
  return false;
}

}  // namespace nanoinfer::signals
