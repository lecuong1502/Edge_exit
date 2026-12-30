#pragma once

// Reads the output directory of `nanoinfer signals` (docs/SPEC.md §6.4) for replay. CUDA-free.

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "exitrules/rules.h"
#include "nanoinfer/io/manifest.h"

namespace nanoinfer::replay {

// One line of trace_index.jsonl.
struct TraceEntry {
  std::uint32_t query_id = 0;
  std::optional<std::uint64_t> seed;
  // The last position at which a method can still exit: thinking is open and tokens are to come.
  std::int64_t last_exit_pos = 0;
};

// What one extractor computed over one trace. Move-only: `checkpoints` point into `answer_ids`.
struct TraceSignals {
  TraceSignals() = default;
  TraceSignals(TraceSignals&&) = default;
  TraceSignals& operator=(TraceSignals&&) = default;

  std::vector<std::int32_t> answer_ids;
  std::vector<exitrules::Checkpoint> checkpoints;
};

struct ExtractorSignals {
  // kNone if no trace has a checkpoint, so that any rule may read it.
  exitrules::SignalType type = exitrules::SignalType::kNone;
  std::vector<TraceSignals> traces;  // In the order of SignalDir::traces.
};

struct SignalDir {
  io::SignalsManifest manifest;
  std::vector<TraceEntry> traces;                      // In file order.
  std::map<std::string, ExtractorSignals> extractors;  // By name@version.
};

// Reads the manifest, the trace index, and the signals of `extractors`. Throws std::runtime_error,
// naming the file, on a schema or provenance mismatch (ADR-0005): another schema version or kind, a
// missing field, an extractor the manifest does not have, a file whose SHA-256 changed, or an
// upstream directory whose manifest changed; and on a record that does not fit its trace. An
// upstream directory that is not on this machine cannot be checked: that is noted on `log`.
SignalDir read_signal_dir(const std::filesystem::path& dir, const std::set<std::string>& extractors,
                          std::ostream& log);

}  // namespace nanoinfer::replay
