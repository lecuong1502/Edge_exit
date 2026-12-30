#pragma once

// A small traces directory for tests of the signal pass and exit answers: chosen output tokens, as
// if the tiny model of fake_model.h had made them from the run spec of fake_run_spec.h.

#include <filesystem>
#include <string>
#include <vector>

#include "nanoinfer/io/manifest.h"
#include "nanoinfer/io/sha256.h"
#include "nanoinfer/io/trace.h"
#include "support/fake_model.h"
#include "support/fake_run_spec.h"

namespace nanoinfer::test_support {

struct FakeTraces {
  std::filesystem::path spec, model, traces;
  std::vector<std::vector<std::int32_t>> prompts;  // As in `outputs`, by trace.
  std::vector<std::vector<std::int32_t>> outputs;
};

// Query 0 has 38 tokens: a prompt of 3 and an output whose steps end at positions 2, 5, 20, and 30,
// with a cue before 7 and `</think>` (5) as output token 33, the last exit position. Query 4 has a
// prompt of 1 and an output of 3 tokens without a step.
inline FakeTraces write_fake_traces(const std::string& name, const FakeRunSpec& spec = {},
                                    std::optional<std::uint64_t> seed = 7) {
  FakeTraces f{.spec = write_run_spec(name + "_spec", spec),
               .model = write_runnable_qwen2(name + "_model"),
               .traces = fresh_dir(name + "_traces"),
               .prompts = {{1, 2, 3}, {99}},
               .outputs = {{}, {60, 61, 62}}};
  for (int i = 0; i < 35; ++i) f.outputs[0].push_back(60 + (i * 17) % 39);
  for (const int i : {1, 4, 19, 29}) f.outputs[0][i] = 20;
  f.outputs[0][7] = 30;
  f.outputs[0][33] = 5;
  const std::vector<std::uint32_t> query_ids = {0, 4};
  std::string text;
  for (std::size_t i = 0; i < f.outputs.size(); ++i) {
    text += io::trace_json({.query_id = query_ids[i],
                            .seed = seed,
                            .output_ids = f.outputs[i],
                            .sampled_logprobs = {},
                            .finish_reason = "max_tokens",
                            .think_end_pos = std::nullopt}) +
            "\n";
  }
  write_file(f.traces / "traces.jsonl", text);
  io::TracesManifest m;
  m.nanoinfer_commit = "0123";
  m.model_id = "test/tiny";
  m.model_revision = "abc123";
  m.precision = "bf16";
  m.lm_head_dtype = "bf16";
  m.checkpoint_sha256 = {{"model.safetensors", io::sha256_file_hex(f.model / "model.safetensors")}};
  m.benchmark = "bench";
  m.split = spec.split;
  m.seed = seed;
  m.sampling = {.temperature = 0.6, .top_p = 0.95, .top_k = 20, .max_new_tokens = 64};
  m.inputs = {{.kind = "runspec",
               .path = f.spec.string(),
               .manifest_sha256 = io::sha256_file_hex(f.spec / "manifest.json")}};
  io::write_manifest(f.traces, m, std::vector<std::string>{"traces.jsonl"});
  return f;
}

}  // namespace nanoinfer::test_support
