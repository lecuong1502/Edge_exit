#include "nanoinfer/replay/sweep.h"

#include <functional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include "nanoinfer/io/json.h"

namespace nanoinfer::replay {

namespace {

using io::JsonValue;
using io::JsonWriter;

// A variant's names come after the branch kind in a side-branch ID: 8 bits (docs/SPEC.md §4.3).
constexpr std::int64_t kMaxExitSuffixes = 256;

// Calls f(name, field) for each parameter of a rule, in the order sweeps vary and write them.
void each_param(exitrules::Never&, auto&&) {}
void each_param(exitrules::Budget& p, auto&& f) { f("tokens", p.tokens); }
void each_param(exitrules::KIdentical& p, auto&& f) { f("k", p.k); }
void each_param(exitrules::Threshold& p, auto&& f) { f("threshold", p.threshold); }
void each_param(exitrules::EmaVariance& p, auto&& f) {
  f("alpha", p.alpha);
  f("delta", p.delta);
  f("from_first", p.from_first);
  f("debias", p.debias);
  f("warmup", p.warmup);
}
void each_param(exitrules::Conformal& p, auto&& f) { f("max_nonconformity", p.max_nonconformity); }

void read_value(const JsonValue& v, std::int64_t& out) { out = v.as_int64(); }
void read_value(const JsonValue& v, double& out) { out = v.as_double(); }
void read_value(const JsonValue& v, bool& out) { out = v.as_bool(); }

// The rule of this name, with its parameters unset.
template <std::size_t I = 0>
exitrules::RuleParams rule_named(const JsonValue& name) {
  if constexpr (I == std::variant_size_v<exitrules::RuleParams>) {
    throw std::runtime_error(name.path() + ": unknown rule '" + std::string(name.as_string()) +
                             "'");
  } else {
    exitrules::RuleParams params(std::in_place_index<I>);
    if (exitrules::rule_name(params) == name.as_string()) return params;
    return rule_named<I + 1>(name);
  }
}

void expand(const JsonValue& entry, std::vector<RuleConfig>& out) {
  RuleConfig base{.params = rule_named(entry.at("rule")), .extractor = {}, .exit_suffix_id = {}};
  std::set<std::string, std::less<>> keys = {"rule"};
  if (!std::holds_alternative<exitrules::Never>(base.params)) {
    keys.emplace("exit_suffix_id");
    const JsonValue id = entry.at("exit_suffix_id");
    base.exit_suffix_id = id.as_int64();
    if (*base.exit_suffix_id < 0 || *base.exit_suffix_id >= kMaxExitSuffixes) {
      throw std::runtime_error(id.path() + ": must be 0 to 255");
    }
  }
  if (exitrules::signal_type(base.params) != exitrules::SignalType::kNone) {
    keys.emplace("extractor");
    base.extractor = entry.at("extractor").as_string();
  }

  // The values each parameter takes.
  std::vector<std::vector<JsonValue>> values;
  std::visit(
      [&](auto& p) {
        each_param(p, [&](const char* name, auto&) {
          keys.emplace(name);
          const JsonValue v = entry.at(name);
          values.push_back(v.is_array() ? v.elements() : std::vector<JsonValue>{v});
          if (values.back().empty()) throw std::runtime_error(v.path() + ": an empty list");
        });
      },
      base.params);
  for (const auto& [key, value] : entry.members()) {
    if (!keys.contains(key)) {
      throw std::runtime_error(value.path() + ": '" +
                               std::string(exitrules::rule_name(base.params)) +
                               "' takes no such key");
    }
  }

  std::vector<std::size_t> at(values.size(), 0);
  while (true) {
    RuleConfig config = base;
    std::visit(
        [&](auto& p) {
          std::size_t i = 0;
          each_param(p, [&](const char*, auto& field) {
            read_value(values[i][at[i]], field);
            ++i;
          });
        },
        config.params);
    try {
      (void)exitrules::make_rule(config.params);
    } catch (const std::invalid_argument& e) {
      throw std::runtime_error(entry.path() + ": " + e.what());
    }
    out.push_back(std::move(config));
    // The next combination: count up, the last parameter first.
    std::size_t i = at.size();
    while (i > 0 && ++at[i - 1] == values[i - 1].size()) at[--i] = 0;
    if (i == 0) return;
  }
}

}  // namespace

std::vector<RuleConfig> read_sweep(const std::filesystem::path& path) {
  const io::JsonDocument doc = io::JsonDocument::read_file(path);
  try {
    for (const auto& [key, value] : doc.root().members()) {
      if (key != "rules") throw std::runtime_error(value.path() + ": unknown key");
    }
    std::vector<RuleConfig> configs;
    for (const JsonValue& entry : doc.root().at("rules").elements()) expand(entry, configs);
    if (configs.empty()) throw std::runtime_error("no rules");
    return configs;
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(path.string() + ": " + e.what());
  }
}

std::string config_json(std::size_t index, const RuleConfig& c) {
  JsonWriter w;
  w.begin_object().key("config").value(static_cast<std::uint64_t>(index));
  w.key("rule").value(exitrules::rule_name(c.params)).key("extractor");
  if (c.extractor) {
    w.value(std::string_view(*c.extractor));
  } else {
    w.null();
  }
  w.key("exit_suffix_id");
  if (c.exit_suffix_id) {
    w.value(*c.exit_suffix_id);
  } else {
    w.null();
  }
  w.key("params").begin_object();
  exitrules::RuleParams params = c.params;
  std::visit(
      [&](auto& p) { each_param(p, [&](const char* name, auto& v) { w.key(name).value(v); }); },
      params);
  w.end_object().end_object();
  return w.finish();
}

}  // namespace nanoinfer::replay
