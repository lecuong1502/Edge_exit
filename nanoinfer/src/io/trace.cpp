#include "nanoinfer/io/trace.h"

#include <algorithm>
#include <cstdio>

#include "nanoinfer/io/json.h"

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

}  // namespace nanoinfer::io
