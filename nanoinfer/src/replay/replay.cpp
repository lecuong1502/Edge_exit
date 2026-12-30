#include "nanoinfer/replay/replay.h"

#include <fstream>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/commit.h"
#include "nanoinfer/io/json.h"
#include "nanoinfer/replay/sweep.h"

namespace nanoinfer::replay {

namespace {

namespace fs = std::filesystem;

void write_optional(io::JsonWriter& w, const auto& value) {
  if (value) {
    w.value(*value);
  } else {
    w.null();
  }
}

std::string decision_json(const TraceEntry& t, std::size_t index, const RuleConfig& c,
                          const Decision& d) {
  io::JsonWriter w;
  w.begin_object().key("query_id").value(t.query_id).key("seed");
  write_optional(w, t.seed);
  w.key("rule").value(exitrules::rule_name(c.params));
  w.key("config").value(static_cast<std::uint64_t>(index)).key("exit_pos");
  write_optional(w, d.exit_pos);
  w.key("exit_suffix_id");
  write_optional(w, d.exit_pos ? c.exit_suffix_id : std::nullopt);
  w.key("checkpoints_evaluated").value(d.checkpoints_evaluated).end_object();
  return w.finish();
}

void close(std::ofstream& out, const fs::path& path) {
  out.close();
  if (!out) throw std::runtime_error("cannot write " + path.string());
}

}  // namespace

Decision decide(exitrules::StoppingRule& rule, const TraceEntry& trace,
                const TraceSignals* signals) {
  rule.reset();
  if (signals == nullptr) {  // Every output token is a checkpoint, and none costs a probe.
    for (std::int64_t p = 1; p <= trace.last_exit_pos; ++p) {
      if (rule.should_exit({.position = p, .exit_position = p, .score = 0.0f, .answer = {}})) {
        return {.exit_pos = p, .checkpoints_evaluated = 0};
      }
    }
    return {};
  }
  Decision d;
  for (const exitrules::Checkpoint& c : signals->checkpoints) {
    ++d.checkpoints_evaluated;
    if (rule.should_exit(c)) {
      d.exit_pos = c.exit_position;
      break;
    }
  }
  return d;
}

void replay(const fs::path& signals, const fs::path& rules, const fs::path& out,
            std::ostream& log) {
  if (fs::exists(out / "manifest.json")) {
    throw std::runtime_error((out / "manifest.json").string() + " exists already");
  }
  const std::vector<RuleConfig> configs = read_sweep(rules);
  std::set<std::string> extractors;
  for (const RuleConfig& c : configs) {
    if (c.extractor) extractors.insert(*c.extractor);
  }
  const SignalDir dir = read_signal_dir(signals, extractors, log);
  for (const RuleConfig& c : configs) {
    if (!c.extractor) continue;
    const exitrules::SignalType type = dir.extractors.at(*c.extractor).type;
    if (type != exitrules::SignalType::kNone && type != exitrules::signal_type(c.params)) {
      throw std::runtime_error(rules.string() + ": rule '" +
                               std::string(exitrules::rule_name(c.params)) +
                               "' cannot read the signal of " + *c.extractor);
    }
  }

  fs::create_directories(out);
  const std::vector<std::string> files = {"configs.jsonl", "decisions.jsonl"};
  std::ofstream configs_out(out / files[0], std::ios::binary);
  std::ofstream decisions_out(out / files[1], std::ios::binary);
  for (std::size_t i = 0; i < configs.size(); ++i) {
    const RuleConfig& c = configs[i];
    configs_out << config_json(i, c) << '\n';
    const auto rule = exitrules::make_rule(c.params);
    const ExtractorSignals* read = c.extractor ? &dir.extractors.at(*c.extractor) : nullptr;
    for (std::size_t t = 0; t < dir.traces.size(); ++t) {
      const Decision d = decide(*rule, dir.traces[t], read ? &read->traces[t] : nullptr);
      decisions_out << decision_json(dir.traces[t], i, c, d) << '\n';
    }
  }
  close(configs_out, out / files[0]);
  close(decisions_out, out / files[1]);
  const io::SignalsManifest& m = dir.manifest;
  io::write_manifest(out,
                     io::DecisionsManifest{.nanoinfer_commit = std::string(nanoinfer_commit()),
                                           .model_id = m.model_id,
                                           .model_revision = m.model_revision,
                                           .precision = m.precision,
                                           .benchmark = m.benchmark,
                                           .split = m.split,
                                           .seeds = m.seeds,
                                           .extractors = {extractors.begin(), extractors.end()},
                                           .inputs = {{.kind = "signals",
                                                       .path = signals.string(),
                                                       .manifest_sha256 = m.manifest_sha256}}},
                     files);
  log << "replayed " << configs.size() << " configs over " << dir.traces.size() << " traces\n";
}

}  // namespace nanoinfer::replay
