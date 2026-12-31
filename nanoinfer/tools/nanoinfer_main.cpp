// nanoinfer: command-line entry point of the engine (docs/SPEC.md §5).
// The subcommand run is added by a later milestone.
#include "nanoinfer/device.h"
#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/runtime/answers.h"
#include "nanoinfer/runtime/generate.h"
#include "nanoinfer/runtime/signals.h"
#include "nanoinfer/version.h"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view kUsage =
    "usage: nanoinfer <command>\n"
    "\n"
    "commands:\n"
    "  device      print CUDA device 0 and check that it is supported (sm_89)\n"
    "  generate    run the queries of a run spec and write their traces\n"
    "  signals     compute signals over stored traces\n"
    "  answers     generate exit answers for stored traces\n"
    "  --version   print the version\n"
    "\n"
    "generate --spec <dir> --model <dir> --out <dir> [options]\n"
    "  --spec <dir>            run spec directory, from `python -m edgeexit.runspec build`\n"
    "  --model <dir>           model directory: a BF16 snapshot, or a quantized model\n"
    "                          from `python -m edgeexit.quant build`\n"
    "  --out <dir>             where to write traces.jsonl and manifest.json; a run that was\n"
    "                          interrupted there resumes, if its settings are the same\n"
    "  --precision <code>      weight precision: bf16 (default), fp8, w4-awq,\n"
    "                          w4-gptq, or w3\n"
    "  --seed <n>              sampler seed (an unsigned 64-bit integer); needed to sample\n"
    "  --greedy                decode greedily, whatever sampling the run spec sets\n"
    "  --max-new-tokens <n>    token limit per query (default: the run spec's)\n"
    "  --max-queries <n>       run only the first n queries\n"
    "  --batch <n>             queries per static batch, 1 to 16 (default 1); changes no output\n"
    "  --logit-hashes          also write logit_hashes.jsonl: a hash of the logits behind each\n"
    "                          output token\n"
    "  --no-cuda-graphs        launch each kernel instead of captured CUDA graphs; changes no\n"
    "                          output, only the speed\n"
    "  --measure               also write measurements.jsonl: GPU time per phase, energy, and\n"
    "                          GPU state per query; needs --batch 1; changes no output\n"
    "  --idle-seconds <n>      how long --measure measures the idle power first (default 10)\n"
    "\n"
    "signals --traces <dir> --model <dir> --out <dir> [--extractors <list>] [options]\n"
    "  --traces <dir>          from `nanoinfer generate`; run from the directory it ran in\n"
    "  --model <dir>           the model the traces were made with\n"
    "  --spec <dir>            use this run spec in place of the traces' own; it must have the "
    "same\n"
    "                          queries and main settings, and may differ in what probes use\n"
    "  --out <dir>             where to write the signals; an interrupted run resumes\n"
    "  --extractors <list>     such as answer_stability@1; separated by commas\n"
    "  --hidden-layers <list>  also store the hidden states of these layers, such as 14,28: 0 is\n"
    "                          the embeddings; only for traces of a dev or train split\n"
    "  --hidden-at <rule>      where: step, every_token, every_n:<n>, cue:<set>, or\n"
    "                          after_cue:<set>\n"
    "  --max-queries <n>       only the first n traces\n"
    "  --batch <n>             side branches decoded at once, 1 to 16 (default 16); changes no\n"
    "                          output\n"
    "  --no-cuda-graphs        as for generate\n"
    "\n"
    "answers --traces <dir> --model <dir> --out <dir> (--requests <file> | --step-stride <n>)\n"
    "        [options]\n"
    "  --out <dir>             where to write answers.jsonl; answers that are there already are\n"
    "                          kept, and not generated again\n"
    "  --requests <file>       JSON lines of query_id, position, and exit_suffix_id\n"
    "  --step-stride <n>       instead: at the first step checkpoint of each trace and every n-th\n"
    "                          after it, for correctness labels\n"
    "  --exit-suffix <n>       with --step-stride: the exit suffix's variant (default 0)\n"
    "  --max-queries <n>       with --step-stride: only the first n traces\n"
    "  --batch, --no-cuda-graphs, --traces, --spec, --model    as for signals\n";

class UsageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

std::int64_t parse_int(std::string_view option, std::string_view text) {
  std::int64_t value = 0;
  const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (err != std::errc() || end != text.data() + text.size()) {
    throw UsageError(std::string(option) + " needs an integer, not '" + std::string(text) + "'");
  }
  return value;
}

std::uint64_t parse_seed(std::string_view text) {
  std::uint64_t value = 0;
  const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (err != std::errc() || end != text.data() + text.size()) {
    throw UsageError("--seed needs an unsigned 64-bit integer, not '" + std::string(text) + "'");
  }
  return value;
}

int parse_batch(std::string_view option, std::string_view text) {
  const std::int64_t batch = parse_int(option, text);
  if (batch < 1 || batch > nanoinfer::kernels::kMaxRows) {
    throw UsageError("--batch needs 1 to " + std::to_string(nanoinfer::kernels::kMaxRows) +
                     ", not " + std::to_string(batch));
  }
  return static_cast<int>(batch);
}

std::vector<std::string> parse_list(std::string_view text) {
  std::vector<std::string> out;
  while (true) {
    const std::size_t comma = text.find(',');
    out.emplace_back(text.substr(0, comma));
    if (comma == std::string_view::npos) return out;
    text.remove_prefix(comma + 1);
  }
}

// Calls take(option, value) for each option; value() gives the text after it. Throws UsageError if
// take() returns false.
template <class Take>
void each_option(std::span<char*> args, Take take) {
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view option = args[i];
    const auto value = [&]() -> std::string_view {
      if (++i == args.size()) throw UsageError(std::string(option) + " needs a value");
      return args[i];
    };
    if (!take(option, value)) throw UsageError("unknown option '" + std::string(option) + "'");
  }
}

// The options that signals and answers share. False if `option` is not one of them.
template <class Options, class Value>
bool take_stored_traces_option(Options& o, std::string_view option, Value value) {
  if (option == "--traces") {
    o.traces_dir = value();
  } else if (option == "--spec") {
    o.spec_dir = value();
  } else if (option == "--model") {
    o.model_dir = value();
  } else if (option == "--out") {
    o.out_dir = value();
  } else if (option == "--max-queries") {
    o.max_queries = parse_int(option, value());
  } else if (option == "--batch") {
    o.batch = parse_batch(option, value());
  } else if (option == "--no-cuda-graphs") {
    o.cuda_graphs = false;
  } else {
    return false;
  }
  return true;
}

template <class Options>
void require_directories(const Options& o, const std::string& command) {
  if (o.traces_dir.empty()) throw UsageError(command + " needs --traces");
  if (o.model_dir.empty()) throw UsageError(command + " needs --model");
  if (o.out_dir.empty()) throw UsageError(command + " needs --out");
}

int cmd_signals(std::span<char*> args) {
  nanoinfer::runtime::SignalsOptions o;
  each_option(args, [&](std::string_view option, auto value) {
    if (take_stored_traces_option(o, option, value)) return true;
    if (option == "--extractors") {
      o.extractors = parse_list(value());
    } else if (option == "--hidden-layers") {
      for (const std::string& layer : parse_list(value())) {
        const std::int64_t n = parse_int(option, layer);
        if (n < 0 || n > 1000) throw UsageError("--hidden-layers: there is no layer " + layer);
        o.hidden_layers.push_back(static_cast<int>(n));
      }
    } else if (option == "--hidden-at") {
      o.hidden_at = value();
    } else {
      return false;
    }
    return true;
  });
  require_directories(o, "signals");
  if (o.extractors.empty() && o.hidden_layers.empty()) {
    throw UsageError("signals needs --extractors or --hidden-layers");
  }
  nanoinfer::runtime::signals(o, std::cerr);
  return 0;
}

int cmd_answers(std::span<char*> args) {
  nanoinfer::runtime::AnswersOptions o;
  std::optional<std::uint32_t> suffix;
  each_option(args, [&](std::string_view option, auto value) {
    if (take_stored_traces_option(o, option, value)) return true;
    if (option == "--requests") {
      o.requests = value();
    } else if (option == "--step-stride") {
      o.step_stride = parse_int(option, value());
    } else if (option == "--exit-suffix") {
      const std::int64_t n = parse_int(option, value());
      if (n < 0 || n > 255) throw UsageError("--exit-suffix needs 0 to 255");
      suffix = static_cast<std::uint32_t>(n);
    } else {
      return false;
    }
    return true;
  });
  require_directories(o, "answers");
  if (o.requests.empty() == !o.step_stride) {
    throw UsageError("answers needs one of --requests and --step-stride");
  }
  if (suffix && !o.step_stride) throw UsageError("--exit-suffix goes with --step-stride");
  o.exit_suffix_id = suffix.value_or(0);
  nanoinfer::runtime::answers(o, std::cerr);
  return 0;
}

int cmd_generate(std::span<char*> args) {
  nanoinfer::runtime::GenerateOptions o;
  each_option(args, [&](std::string_view option, auto value) {
    if (option == "--spec") {
      o.spec_dir = value();
    } else if (option == "--model") {
      o.model_dir = value();
    } else if (option == "--out") {
      o.out_dir = value();
    } else if (option == "--precision") {
      o.precision = value();
    } else if (option == "--seed") {
      o.seed = parse_seed(value());
    } else if (option == "--greedy") {
      o.greedy = true;
    } else if (option == "--max-new-tokens") {
      o.max_new_tokens = parse_int(option, value());
    } else if (option == "--max-queries") {
      o.max_queries = parse_int(option, value());
    } else if (option == "--batch") {
      o.batch = parse_batch(option, value());
    } else if (option == "--logit-hashes") {
      o.logit_hashes = true;
    } else if (option == "--no-cuda-graphs") {
      o.cuda_graphs = false;
    } else if (option == "--measure") {
      o.measure = true;
    } else if (option == "--idle-seconds") {
      const std::int64_t seconds = parse_int(option, value());
      if (seconds < 1 || seconds > 3600) {
        throw UsageError("--idle-seconds needs 1 to 3600, not " + std::to_string(seconds));
      }
      o.idle_window = std::chrono::seconds(seconds);
    } else {
      return false;
    }
    return true;
  });
  if (o.spec_dir.empty()) throw UsageError("generate needs --spec");
  if (o.model_dir.empty()) throw UsageError("generate needs --model");
  if (o.out_dir.empty()) throw UsageError("generate needs --out");
  nanoinfer::runtime::generate(o, std::cerr);
  return 0;
}

int cmd_device() {
  const nanoinfer::DeviceInfo info = nanoinfer::query_device(0);
  std::cout << "device 0: " << info.name << "\n"
            << "  compute capability: " << nanoinfer::arch_name(info) << "\n"
            << "  SMs: " << info.sm_count << "\n"
            << "  memory: " << (info.total_memory_bytes >> 20) << " MiB\n";
  if (const auto reason = nanoinfer::unsupported_reason(info)) {
    std::cerr << "error: " << *reason << "\n";
    return 1;
  }
  std::cout << "  supported: yes\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << kUsage;
    return 2;
  }
  const std::string_view command = argv[1];
  const std::span<char*> args(argv + 2, static_cast<std::size_t>(argc - 2));
  try {
    if (command == "generate") return cmd_generate(args);
    if (command == "signals") return cmd_signals(args);
    if (command == "answers") return cmd_answers(args);
    if (!args.empty()) throw UsageError("'" + std::string(command) + "' takes no arguments");
    if (command == "--version") {
      std::cout << "nanoinfer " << nanoinfer::version() << "\n";
      return 0;
    }
    if (command == "device") {
      return cmd_device();
    }
  } catch (const UsageError& e) {
    std::cerr << "error: " << e.what() << "\n" << kUsage;
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  std::cerr << "error: unknown command '" << command << "'\n" << kUsage;
  return 2;
}
