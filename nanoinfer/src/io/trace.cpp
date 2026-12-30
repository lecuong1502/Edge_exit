#include "nanoinfer/io/trace.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <stdexcept>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/records.h"

namespace nanoinfer::io {

namespace {

void seed_value(JsonWriter& w, std::optional<std::uint64_t> seed) {
  if (seed) {
    w.value(*seed);
  } else {
    w.null();
  }
}

}  // namespace

std::optional<std::int64_t> think_end_pos(std::span<const std::int32_t> output_ids,
                                          std::span<const std::vector<std::int32_t>> spellings) {
  for (std::size_t i = 0; i < output_ids.size(); ++i) {
    for (const std::vector<std::int32_t>& s : spellings) {
      if (!s.empty() && s.size() <= output_ids.size() - i &&
          std::equal(s.begin(), s.end(), output_ids.begin() + static_cast<std::ptrdiff_t>(i))) {
        return static_cast<std::int64_t>(i);
      }
    }
  }
  return std::nullopt;
}

std::int64_t last_exit_pos(std::span<const std::int32_t> output_ids,
                           std::span<const std::vector<std::int32_t>> spellings) {
  if (output_ids.empty()) throw std::invalid_argument("last_exit_pos: a trace without tokens");
  for (std::size_t end = 1; end < output_ids.size(); ++end) {
    const auto prefix = output_ids.first(end);
    for (const std::vector<std::int32_t>& s : spellings) {
      if (!s.empty() && s.size() <= end && std::ranges::equal(prefix.last(s.size()), s)) {
        return static_cast<std::int64_t>(end) - 1;
      }
    }
  }
  return static_cast<std::int64_t>(output_ids.size()) - 1;
}

std::string trace_json(const TraceRecord& r) {
  JsonWriter w;
  w.begin_object().key("query_id").value(r.query_id).key("seed");
  seed_value(w, r.seed);
  w.key("output_ids").array(r.output_ids).key("sampled_logprobs").array(r.sampled_logprobs);
  w.key("finish_reason").value(r.finish_reason).key("think_end_pos");
  if (r.think_end_pos) {
    w.value(*r.think_end_pos);
  } else {
    w.null();
  }
  w.end_object();
  return w.finish();
}

std::string logit_hashes_json(std::uint32_t query_id, std::optional<std::uint64_t> seed,
                              std::span<const std::uint64_t> hashes) {
  JsonWriter w;
  w.begin_object().key("query_id").value(query_id).key("seed");
  seed_value(w, seed);
  w.key("logit_hashes").begin_array();
  for (const std::uint64_t h : hashes) {
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
    w.value(std::string_view(hex, 16));
  }
  w.end_array().end_object();
  return w.finish();
}

TraceSet read_traces(const std::filesystem::path& dir) {
  TracesManifestFile m = read_traces_manifest(dir);
  TraceSet out{.manifest = std::move(m.manifest),
               .manifest_sha256 = std::move(m.manifest_sha256),
               .traces = {}};
  std::set<std::uint32_t> seen;
  const std::string name = "traces.jsonl";
  each_record(dir / name, read_listed(dir, m.files, name), [&](const JsonValue& r) {
    TraceRecord t;
    t.query_id = record_query_id(r);
    t.seed = record_seed(r);
    t.output_ids = record_token_ids(r.at("output_ids"));
    for (const JsonValue& v : r.at("sampled_logprobs").elements()) {
      t.sampled_logprobs.push_back(static_cast<float>(v.as_double()));
    }
    const std::string_view reason = r.at("finish_reason").as_string();
    if (reason != "eos" && reason != "max_tokens") {
      throw std::runtime_error("finish_reason is '" + std::string(reason) + "'");
    }
    t.finish_reason = reason == "eos" ? "eos" : "max_tokens";
    const JsonValue pos = r.at("think_end_pos");
    if (!pos.is_null()) t.think_end_pos = pos.as_int64();
    if (t.output_ids.empty()) throw std::runtime_error("a trace without tokens");
    if (t.seed != out.manifest.seed) throw std::runtime_error("the manifest has another seed");
    if (!seen.insert(t.query_id).second) throw std::runtime_error("the query appears twice");
    out.traces.push_back(std::move(t));
  });
  return out;
}

}  // namespace nanoinfer::io
