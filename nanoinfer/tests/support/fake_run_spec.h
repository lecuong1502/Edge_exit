#pragma once

// A small run spec directory (runspec.json, queries.jsonl, manifest.json) for tests.

#include <cstdint>
#include <filesystem>
#include <string>

#include "nanoinfer/io/sha256.h"
#include "support/safetensors_builder.h"

namespace nanoinfer::test_support {

struct FakeRunSpec {
  std::string kind = "runspec";
  int schema_version = 1;
  std::string model_revision = "abc123";
  std::string manifest_revision = "abc123";
  std::string split = "test";
  int vocab_size = 100;
  int eos_id = 9;  // Beside 7.
  double temperature = 0.6;
  double top_p = 0.95;
  int top_k = 20;
  int max_new_tokens = 64;
  int query_count = 2;
  std::string think_end_ids = "[[5], [8, 6]]";  // Two spellings, as for a plain-text </think>.
  bool list_queries = true;                     // In the manifest's "files".
  // What the signal pass and exit answers read (docs/SPEC.md §6.2).
  std::string branches =
      R"("step_boundary_ids": [20, 21],
      "cue_ids": {"Wait": [[30], [31]], "hmm": [[32], [33, 34]]},
      "cue_sets": {"deer": ["Wait"], "lynx": ["hmm", "Wait"]},
      "probe_prompts": [{"variant": 0, "name": "a", "ids": [40, 41]},
                        {"variant": 1, "name": "b", "ids": [42]},
                        {"variant": 2, "name": "dynasor.probe", "ids": [43, 44]},
                        {"variant": 3, "name": "eat.prefix", "ids": [48, 5, 49]},
                        {"variant": 4, "name": "deer.inducer", "ids": [60, 61, 62]},
                        {"variant": 5, "name": "deer.inducer_gpqa", "ids": [63]}],
      "stop_strings": [{"name": "deer.trial_answer", "states": 2,
                        "tokens": [[45, 1, 1], [46, 0, -1], [47, -1, -1]]},
                       {"name": "dynasor.hesitation", "case_sensitive": false, "states": 1,
                        "tokens": [[70, -1], [71, -1]]}],
      "brace_tokens": [[45, -1, -1, null], [46, 0, 1, null], [47, -1, -1, 47]],
      "exit_suffixes": [{"variant": 0, "ids": [5, 50]}, {"variant": 1, "ids": [5, 51, 52]}],
      "branch_kind_codes": {"trial_answer": 1, "probe": 2, "exit_answer": 3, "label_answer": 4})";
  std::string queries =
      "{\"query_id\": 0, \"source_id\": \"a\", \"prompt_ids\": [1, 2, 3], \"meta\": {}}\n"
      "{\"query_id\": 4, \"source_id\": \"b\", \"prompt_ids\": [99], \"meta\": {}}\n";
};

inline std::filesystem::path write_run_spec(const std::string& name, const FakeRunSpec& f = {}) {
  const auto dir = fresh_dir(name);
  const std::string spec =
      R"({"query_count": )" + std::to_string(f.query_count) +
      R"(, "model": {"model_id": "test/tiny", "revision": ")" + f.model_revision +
      R"("}, "benchmark": {"name": "bench"}, "vocab_size": )" + std::to_string(f.vocab_size) +
      R"(, "eos_ids": [7, )" + std::to_string(f.eos_id) + R"(], "think_end_ids": )" +
      f.think_end_ids + ", " + f.branches + R"(, "sampling": {
        "trial_answer": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 5},
        "probe": {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 4},
        "exit_answer": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 6},
        "label_answer": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 3},
        "main": {"temperature": )" +
      std::to_string(f.temperature) + R"(, "top_p": )" + std::to_string(f.top_p) +
      R"(, "top_k": )" + std::to_string(f.top_k) + R"(, "max_new_tokens": )" +
      std::to_string(f.max_new_tokens) + "}}}\n";
  auto hash = [](const std::string& s) { return io::sha256_hex(std::as_bytes(std::span(s))); };
  std::string files = R"("runspec.json": ")" + hash(spec) + "\"";
  if (f.list_queries) files += R"(, "queries.jsonl": ")" + hash(f.queries) + "\"";
  write_file(dir / "runspec.json", spec);
  write_file(dir / "queries.jsonl", f.queries);
  write_file(dir / "manifest.json",
             R"({"schema_version": )" + std::to_string(f.schema_version) + R"(, "kind": ")" +
                 f.kind + R"(", "model_id": "test/tiny", "model_revision": ")" +
                 f.manifest_revision + R"(", "benchmark": "bench", "split": ")" + f.split +
                 R"(", "files": {)" + files + "}}\n");
  return dir;
}

}  // namespace nanoinfer::test_support
