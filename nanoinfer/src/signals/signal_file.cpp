#include "nanoinfer/signals/signal_file.h"

#include <stdexcept>

#include "nanoinfer/io/json.h"

namespace nanoinfer::signals {

namespace {

void begin(io::JsonWriter& w, std::uint32_t query_id, std::optional<std::uint64_t> seed) {
  w.begin_object().key("query_id").value(query_id).key("seed").value_or_null(seed);
}

void write_checkpoints(io::JsonWriter& w, CheckpointKind kind,
                       std::span<const Checkpoint> checkpoints) {
  std::vector<std::int64_t> positions, exits;
  for (const Checkpoint& c : checkpoints) {
    positions.push_back(c.position);
    exits.push_back(c.exit_position);
  }
  w.key("checkpoint_kind").value(kind_name(kind)).key("positions").array(positions);
  if (exits != positions) w.key("exit_positions").array(exits);
}

}  // namespace

std::string signal_json(std::uint32_t query_id, std::optional<std::uint64_t> seed,
                        CheckpointKind kind, std::span<const Checkpoint> checkpoints,
                        std::span<const SignalValue> values, const ProbeCost& cost) {
  if (values.size() != checkpoints.size()) {
    throw std::invalid_argument("signal_json: " + std::to_string(checkpoints.size()) +
                                " checkpoints but " + std::to_string(values.size()) + " values");
  }
  io::JsonWriter w;
  begin(w, query_id, seed);
  write_checkpoints(w, kind, checkpoints);
  w.key("values").begin_array();
  for (const SignalValue& v : values) {
    if (v.index() != values.front().index()) {
      throw std::invalid_argument("signal_json: scores and trial answers in one file");
    }
    if (const float* score = std::get_if<float>(&v)) {
      w.value(*score);
    } else {
      w.array(std::get<std::vector<std::int32_t>>(v));
    }
  }
  w.end_array().key("probe_tokens").value(cost.tokens);
  w.key("probe_forwards").value(cost.forwards).end_object();
  return w.finish();
}

std::string trace_index_json(std::uint32_t query_id, std::optional<std::uint64_t> seed,
                             std::int64_t last_exit_pos) {
  io::JsonWriter w;
  begin(w, query_id, seed);
  w.key("last_exit_pos").value(last_exit_pos).end_object();
  return w.finish();
}

std::string hidden_index_json(std::uint32_t query_id, std::optional<std::uint64_t> seed,
                              CheckpointKind kind, std::span<const Checkpoint> checkpoints,
                              std::int64_t first_row, std::int64_t width) {
  io::JsonWriter w;
  begin(w, query_id, seed);
  write_checkpoints(w, kind, checkpoints);
  w.key("first_row").value(first_row).key("width").value(width).end_object();
  return w.finish();
}

}  // namespace nanoinfer::signals
