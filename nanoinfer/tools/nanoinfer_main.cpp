// nanoinfer: command-line entry point of the engine (docs/SPEC.md §5).
// Subcommands signals, answers, and run are added by later milestones.
#include "nanoinfer/device.h"
#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/runtime/generate.h"
#include "nanoinfer/version.h"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

constexpr std::string_view kUsage =
    "usage: nanoinfer <command>\n"
    "\n"
    "commands:\n"
    "  device      print CUDA device 0 and check that it is supported (sm_89)\n"
    "  generate    run the queries of a run spec and write their traces\n"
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
    "  --idle-seconds <n>      how long --measure measures the idle power first (default 10)\n";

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

int cmd_generate(std::span<char*> args) {
  nanoinfer::runtime::GenerateOptions o;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view option = args[i];
    auto value = [&]() -> std::string_view {
      if (++i == args.size()) throw UsageError(std::string(option) + " needs a value");
      return args[i];
    };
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
      const std::int64_t batch = parse_int(option, value());
      if (batch < 1 || batch > nanoinfer::kernels::kMaxRows) {
        throw UsageError("--batch needs 1 to " + std::to_string(nanoinfer::kernels::kMaxRows) +
                         ", not " + std::to_string(batch));
      }
      o.batch = static_cast<int>(batch);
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
      throw UsageError("unknown option '" + std::string(option) + "'");
    }
  }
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
