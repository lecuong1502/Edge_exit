#include "nanoinfer/replay/signal_dir.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"

namespace nanoinfer::replay {

namespace {

namespace fs = std::filesystem;
using exitrules::Checkpoint;
using exitrules::SignalType;
using io::JsonValue;

constexpr std::string_view kTraceIndex = "trace_index.jsonl";

[[noreturn]] void refuse(const std::string& what) { throw std::runtime_error(what); }

// The text of a file the manifest lists, if it still has the hash recorded there.
std::string read_listed(const fs::path& dir, const io::SignalsManifest& manifest,
                        const std::string& name) {
  const std::string path = (dir / "manifest.json").string();
  const auto listed = manifest.files.find(name);
  if (listed == manifest.files.end()) refuse(path + ": does not list " + name);
  std::ifstream in(dir / name, std::ios::binary);
  if (!in) refuse(path + ": cannot read listed file " + name);
  std::string text(std::istreambuf_iterator<char>(in), {});
  if (io::sha256_hex(std::as_bytes(std::span(text))) != listed->second) {
    refuse(path + ": the SHA-256 of " + name + " does not match the manifest");
  }
  return text;
}

// Calls f(record) for each line, adding the file and line number to what it throws.
void each_record(const fs::path& path, std::string_view text, auto&& f) {
  for (int number = 1; !text.empty(); ++number) {
    const std::size_t end = text.find('\n');
    try {
      const io::JsonDocument doc = io::JsonDocument::parse(text.substr(0, end));
      f(doc.root());
    } catch (const std::runtime_error& e) {
      refuse(path.string() + ":" + std::to_string(number) + ": " + e.what());
    }
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
  }
}

std::uint32_t query_id(const JsonValue& record) {
  const std::uint64_t id = record.at("query_id").as_uint64();
  if (id > std::numeric_limits<std::uint32_t>::max()) refuse("query_id does not fit in 32 bits");
  return static_cast<std::uint32_t>(id);
}

std::optional<std::uint64_t> seed(const JsonValue& record) {
  const JsonValue v = record.at("seed");
  return v.is_null() ? std::nullopt : std::optional(v.as_uint64());
}

std::vector<TraceEntry> read_index(const fs::path& path, std::string_view text,
                                   const io::SignalsManifest& manifest) {
  std::vector<TraceEntry> traces;
  std::set<std::pair<std::uint32_t, std::optional<std::uint64_t>>> seen;
  const std::set<std::optional<std::uint64_t>> seeds(manifest.seeds.begin(), manifest.seeds.end());
  each_record(path, text, [&](const JsonValue& r) {
    const TraceEntry t{.query_id = query_id(r),
                       .seed = seed(r),
                       .last_exit_pos = r.at("last_exit_pos").as_int64()};
    if (!seen.emplace(t.query_id, t.seed).second) refuse("the query and seed appear twice");
    if (!seeds.contains(t.seed)) refuse("the manifest does not have this seed");
    if (t.last_exit_pos < 0) refuse("last_exit_pos is negative");
    traces.push_back(t);
  });
  return traces;
}

// The score as the extractor had it. The file holds the shortest text that reads back to the same
// float, whose double is another number.
float score(const JsonValue& v) {
  const auto x = static_cast<float>(v.as_double());
  if (!std::isfinite(x)) refuse(v.path() + ": does not fit in a float");
  return x;
}

TraceSignals read_trace(const JsonValue& r, const TraceEntry& trace, SignalType& type) {
  const auto positions = r.at("positions").elements();
  const auto values = r.at("values").elements();
  if (positions.size() != values.size()) {
    refuse(std::to_string(positions.size()) + " positions but " + std::to_string(values.size()) +
           " values");
  }
  std::vector<JsonValue> exits = positions;
  if (const auto given = r.find("exit_positions")) {
    exits = given->elements();
    if (exits.size() != positions.size()) refuse("positions and exit_positions differ in length");
  }

  TraceSignals out;
  std::vector<std::size_t> answer_ends;
  std::int64_t previous = -1;
  for (std::size_t i = 0; i < positions.size(); ++i) {
    const SignalType got = values[i].is_array() ? SignalType::kAnswer : SignalType::kScore;
    if (type == SignalType::kNone) type = got;
    if (got != type) refuse(values[i].path() + ": the file mixes scores and answers");
    Checkpoint c{.position = positions[i].as_int64(),
                 .exit_position = exits[i].as_int64(),
                 .score = 0.0f,
                 .answer = {}};
    if (c.position < 0) refuse(positions[i].path() + ": a negative position");
    if (c.position <= previous) refuse(positions[i].path() + ": positions must increase");
    if (c.position > trace.last_exit_pos) {
      refuse(positions[i].path() + ": after the trace's last_exit_pos");
    }
    if (c.exit_position < 0 || c.exit_position > c.position) {
      refuse(exits[i].path() + ": the exit position is not between 0 and the checkpoint");
    }
    previous = c.position;
    if (type == SignalType::kScore) {
      c.score = score(values[i]);
    } else {
      for (const JsonValue& id : values[i].elements()) {
        const std::int64_t token = id.as_int64();
        if (token < 0 || token > std::numeric_limits<std::int32_t>::max()) {
          refuse(id.path() + ": not a token ID");
        }
        out.answer_ids.push_back(static_cast<std::int32_t>(token));
      }
      answer_ends.push_back(out.answer_ids.size());
    }
    out.checkpoints.push_back(c);
  }
  // Only now, since answer_ids no longer grows.
  for (std::size_t i = 0, begin = 0; i < answer_ends.size(); begin = answer_ends[i++]) {
    out.checkpoints[i].answer =
        std::span<const std::int32_t>(out.answer_ids).subspan(begin, answer_ends[i] - begin);
  }
  return out;
}

ExtractorSignals read_extractor(const fs::path& path, std::string_view text,
                                const std::vector<TraceEntry>& traces) {
  ExtractorSignals out;
  each_record(path, text, [&](const JsonValue& r) {
    const std::size_t i = out.traces.size();
    if (i == traces.size() || query_id(r) != traces[i].query_id || seed(r) != traces[i].seed) {
      refuse("not the trace at this place in " + std::string(kTraceIndex));
    }
    out.traces.push_back(read_trace(r, traces[i], out.type));
  });
  if (out.traces.size() != traces.size()) {
    refuse(path.string() + ": has " + std::to_string(out.traces.size()) + " of " +
           std::to_string(traces.size()) + " traces");
  }
  return out;
}

void check_inputs(const fs::path& dir, const io::SignalsManifest& manifest, std::ostream& log) {
  for (const io::ManifestInput& in : manifest.inputs) {
    const fs::path upstream = fs::path(in.path) / "manifest.json";
    if (!fs::exists(upstream)) {
      log << "note: " << in.path << " is not here, so whether it changed is not checked\n";
    } else if (io::sha256_file_hex(upstream) != in.manifest_sha256) {
      refuse((dir / "manifest.json").string() + ": input " + in.path +
             " changed since the signals were made");
    }
  }
}

}  // namespace

SignalDir read_signal_dir(const fs::path& dir, const std::set<std::string>& extractors,
                          std::ostream& log) {
  SignalDir out{.manifest = io::read_signals_manifest(dir), .traces = {}, .extractors = {}};
  const std::set<std::string> known(out.manifest.extractors.begin(), out.manifest.extractors.end());
  for (const std::string& name : extractors) {
    if (!known.contains(name)) {
      refuse((dir / "manifest.json").string() + ": has no extractor " + name);
    }
  }
  check_inputs(dir, out.manifest, log);
  const std::string index(kTraceIndex);
  out.traces = read_index(dir / index, read_listed(dir, out.manifest, index), out.manifest);
  for (const std::string& name : extractors) {
    const std::string file = "signals/" + name + ".jsonl";
    out.extractors.emplace(
        name, read_extractor(dir / file, read_listed(dir, out.manifest, file), out.traces));
  }
  return out;
}

}  // namespace nanoinfer::replay
