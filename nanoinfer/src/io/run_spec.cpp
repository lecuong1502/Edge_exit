#include "nanoinfer/io/run_spec.h"

#include <fstream>
#include <limits>
#include <unordered_set>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/sha256.h"

namespace nanoinfer::io {

namespace {

namespace fs = std::filesystem;

constexpr std::int64_t kSchemaVersion = 1;

[[noreturn]] void fail(const fs::path& where, const std::string& what) {
  throw RunSpecError(where.string() + ": " + what);
}

// Checks the manifest and that every listed file still has its recorded hash.
void check_manifest(const JsonValue& manifest, const fs::path& dir) {
  const fs::path path = dir / "manifest.json";
  if (const auto v = manifest.at("schema_version").as_int64(); v != kSchemaVersion) {
    fail(path, "schema_version " + std::to_string(v) + ", this reader supports " +
                   std::to_string(kSchemaVersion));
  }
  if (const auto kind = manifest.at("kind").as_string(); kind != "runspec") {
    fail(path, "kind is '" + std::string(kind) + "', expected 'runspec'");
  }
  const JsonValue files = manifest.at("files");
  for (const char* name : {"runspec.json", "queries.jsonl"}) {
    if (!files.contains(name)) fail(path, std::string("does not list ") + name);
  }
  for (const auto& [name, digest] : files.members()) {
    const fs::path file = dir / name;
    if (!fs::exists(file)) fail(path, "listed file " + std::string(name) + " is missing");
    if (sha256_file_hex(file) != digest.as_string()) {
      fail(path, "the SHA-256 of " + std::string(name) + " does not match the manifest");
    }
  }
}

std::int32_t token_id(const JsonValue& v, std::int64_t vocab_size) {
  const std::int64_t id = v.as_int64();
  if (id < 0 || id >= vocab_size) {
    throw std::runtime_error(v.path() + ": token " + std::to_string(id) +
                             " is outside the vocabulary");
  }
  return static_cast<std::int32_t>(id);
}

std::vector<std::int32_t> token_ids(const JsonValue& array, std::int64_t vocab_size) {
  std::vector<std::int32_t> ids;
  for (const JsonValue& v : array.elements()) ids.push_back(token_id(v, vocab_size));
  if (ids.empty()) throw std::runtime_error(array.path() + ": no token IDs");
  return ids;
}

Sampling sampling(const JsonValue& v) {
  const Sampling s{.temperature = v.at("temperature").as_double(),
                   .top_p = v.at("top_p").as_double(),
                   .top_k = v.at("top_k").as_int64(),
                   .max_new_tokens = v.at("max_new_tokens").as_int64()};
  if (!(s.temperature >= 0.0) || !(s.top_p > 0.0 && s.top_p <= 1.0) || s.top_k < 0 ||
      s.top_k > std::numeric_limits<std::int32_t>::max()) {
    throw std::runtime_error(v.path() +
                             ": temperature must be >= 0, top_p in (0, 1], and top_k "
                             ">= 0 (and fit in 32 bits)");
  }
  return s;
}

std::vector<std::vector<std::int32_t>> spellings(const JsonValue& array, std::int64_t vocab_size) {
  std::vector<std::vector<std::int32_t>> out;
  for (const JsonValue& ids : array.elements()) out.push_back(token_ids(ids, vocab_size));
  return out;
}

// The ids of probe_prompts or exit_suffixes, whose variants must be their indices.
std::vector<std::vector<std::int32_t>> inserted(const JsonValue& array, std::int64_t vocab_size) {
  std::vector<std::vector<std::int32_t>> out;
  for (const JsonValue& v : array.elements()) {
    if (v.at("variant").as_uint64() != out.size()) {
      throw std::runtime_error(v.path() + ": its variant is not its index");
    }
    out.push_back(token_ids(v.at("ids"), vocab_size));
  }
  return out;
}

StopTable stop_table(const JsonValue& v, std::int64_t vocab_size) {
  const std::int64_t states = v.at("states").as_int64();
  if (states < 1 || states > 1024) throw std::runtime_error(v.path() + ": not a stop table");
  StopTable out{.states = static_cast<std::int32_t>(states), .next = {}};
  for (const JsonValue& row : v.at("tokens").elements()) {
    const auto cells = row.elements();
    if (std::ssize(cells) != states + 1) {
      throw std::runtime_error(row.path() + ": not a next state for each state");
    }
    std::vector<std::int32_t> next;
    for (std::size_t i = 1; i < cells.size(); ++i) {
      const std::int64_t state = cells[i].as_int64();
      if (state < -1 || state >= states) throw std::runtime_error(row.path() + ": no such state");
      next.push_back(static_cast<std::int32_t>(state));
    }
    out.next.emplace(token_id(cells[0], vocab_size), std::move(next));
  }
  return out;
}

// What the signal pass and exit-answer generation read.
void read_branches(const JsonValue& spec, RunSpec& out) {
  out.step_boundary_ids = token_ids(spec.at("step_boundary_ids"), out.vocab_size);
  const JsonValue cues = spec.at("cue_ids");
  for (const auto& [set, names] : spec.at("cue_sets").members()) {
    auto& all = out.cue_sets[std::string(set)];
    for (const JsonValue& name : names.elements()) {
      for (auto& ids : spellings(cues.at(name.as_string()), out.vocab_size)) {
        all.push_back(std::move(ids));
      }
    }
  }
  if (const auto braces = spec.find("brace_tokens")) {
    out.brace_tokens.emplace();
    for (const JsonValue& row : braces->elements()) {
      const auto id = row[0].as_int64();
      BraceToken t{.low = row[1].as_int64(), .net = row[2].as_int64()};
      const std::int64_t keep = row[3].is_null() ? -1 : row[3].as_int64();
      if (keep >= 0) t.keep = static_cast<std::int32_t>(keep);
      if (id < 0 || keep >= out.vocab_size || id >= out.vocab_size || t.low > 0 || t.low > t.net) {
        throw std::runtime_error(row.path() + ": not a brace token");
      }
      out.brace_tokens->emplace(static_cast<std::int32_t>(id), t);
    }
  }
  if (const auto stops = spec.find("stop_strings")) {
    for (const JsonValue& v : stops->elements()) {
      out.stop_strings[std::string(v.at("name").as_string())] = stop_table(v, out.vocab_size);
    }
  }
  out.probe_prompts = inserted(spec.at("probe_prompts"), out.vocab_size);
  for (const JsonValue& v : spec.at("probe_prompts").elements()) {
    out.probe_prompt_names.emplace_back(v.at("name").as_string());
  }
  out.exit_suffixes = inserted(spec.at("exit_suffixes"), out.vocab_size);
  for (const auto& [kind, name] :
       {std::pair{BranchKind::kTrialAnswer, "trial_answer"}, std::pair{BranchKind::kProbe, "probe"},
        std::pair{BranchKind::kExitAnswer, "exit_answer"},
        std::pair{BranchKind::kLabelAnswer, "label_answer"}}) {
    const JsonValue code = spec.at("branch_kind_codes").at(name);
    if (code.as_uint64() >= 128) throw std::runtime_error(code.path() + ": does not fit in 7 bits");
    out.side_branches[kind] = {.code = static_cast<std::uint32_t>(code.as_uint64()),
                               .sampling = sampling(spec.at("sampling").at(name))};
  }
}

Query query(const JsonValue& v, std::int64_t vocab_size) {
  const std::uint64_t id = v.at("query_id").as_uint64();
  if (id > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("query_id " + std::to_string(id) + " does not fit in 32 bits");
  }
  return {.query_id = static_cast<std::uint32_t>(id),
          .prompt_ids = token_ids(v.at("prompt_ids"), vocab_size)};
}

std::vector<Query> read_queries(const fs::path& path, std::int64_t vocab_size) {
  std::vector<Query> queries;
  std::unordered_set<std::uint32_t> seen;
  std::ifstream in(path);
  std::string line;
  for (int number = 1; std::getline(in, line); ++number) {
    try {
      queries.push_back(query(JsonDocument::parse(line).root(), vocab_size));
      const std::uint32_t id = queries.back().query_id;
      if (!seen.insert(id).second) {
        throw std::runtime_error("query_id " + std::to_string(id) + " appears twice");
      }
    } catch (const std::runtime_error& e) {
      throw RunSpecError(path.string() + ":" + std::to_string(number) + ": " + e.what());
    }
  }
  return queries;
}

}  // namespace

RunSpec read_run_spec(const fs::path& dir) {
  fs::path reading = dir / "manifest.json";
  try {
    const JsonDocument manifest_doc = JsonDocument::read_file(reading);
    const JsonValue manifest = manifest_doc.root();
    check_manifest(manifest, dir);
    RunSpec out;
    out.benchmark = manifest.at("benchmark").as_string();
    out.split = manifest.at("split").as_string();
    out.manifest_sha256 = sha256_file_hex(dir / "manifest.json");

    reading = dir / "runspec.json";
    const JsonDocument spec_doc = JsonDocument::read_file(reading);
    const JsonValue spec = spec_doc.root();
    out.model_id = spec.at("model").at("model_id").as_string();
    out.model_revision = spec.at("model").at("revision").as_string();
    if (out.model_id != manifest.at("model_id").as_string() ||
        out.model_revision != manifest.at("model_revision").as_string()) {
      fail(reading, "the model ID or revision differs from the manifest's");
    }
    out.vocab_size = spec.at("vocab_size").as_int64();
    out.eos_ids = token_ids(spec.at("eos_ids"), out.vocab_size);
    out.think_end_ids = spellings(spec.at("think_end_ids"), out.vocab_size);
    out.main_sampling = sampling(spec.at("sampling").at("main"));
    read_branches(spec, out);
    out.queries = read_queries(dir / "queries.jsonl", out.vocab_size);
    if (const auto n = spec.at("query_count").as_uint64(); n != out.queries.size()) {
      fail(reading, "query_count is " + std::to_string(n) + ", but queries.jsonl holds " +
                        std::to_string(out.queries.size()) + " queries");
    }
    return out;
  } catch (const RunSpecError&) {
    throw;
  } catch (const std::runtime_error& e) {
    fail(reading, e.what());
  }
}

void require_same_traces(const RunSpec& made, const RunSpec& other) {
  const auto require = [](bool same, const std::string& what) {
    if (!same) {
      throw RunSpecError("the run spec has " + what + " than the one the traces were made from");
    }
  };
  require(made.model_id == other.model_id && made.model_revision == other.model_revision,
          "another model");
  require(made.benchmark == other.benchmark && made.split == other.split,
          "another benchmark or split");
  require(made.vocab_size == other.vocab_size && made.eos_ids == other.eos_ids &&
              made.think_end_ids == other.think_end_ids,
          "another vocabulary, or other EOS or </think> tokens,");
  require(made.main_sampling == other.main_sampling, "other main sampling settings");
  require(made.queries == other.queries, "other queries or prompts");
}

}  // namespace nanoinfer::io
