// edgeexit-replay: applies stopping rules to stored signals (docs/SPEC.md §5, §6.5). No CUDA.

#include <exception>
#include <filesystem>
#include <iostream>
#include <string_view>

#include "exitrules/version.h"
#include "nanoinfer/replay/replay.h"

namespace {

constexpr std::string_view kUsage =
    "usage: edgeexit-replay --signals <dir> --rules <file> --out <dir>\n"
    "\n"
    "  --signals <dir>   signals directory, from `nanoinfer signals`\n"
    "  --rules <file>    stopping rules and their parameter grids, in JSON\n"
    "  --out <dir>       where to write decisions.jsonl, configs.jsonl, and manifest.json\n"
    "  --version         print the version\n";

int usage_error(std::string_view what, std::string_view option = "") {
  std::cerr << "error: " << what << option << "\n" << kUsage;
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path signals, rules, out;
  for (int i = 1; i < argc; ++i) {
    const std::string_view option = argv[i];
    if (option == "--version") {
      std::cout << "edgeexit-replay " << exitrules::version() << "\n";
      return 0;
    }
    std::filesystem::path* target = option == "--signals" ? &signals
                                    : option == "--rules" ? &rules
                                    : option == "--out"   ? &out
                                                          : nullptr;
    if (target == nullptr) return usage_error("unknown option ", option);
    if (++i == argc) return usage_error("a value is missing after ", option);
    *target = argv[i];
  }
  if (signals.empty()) return usage_error("--signals is needed");
  if (rules.empty()) return usage_error("--rules is needed");
  if (out.empty()) return usage_error("--out is needed");
  try {
    nanoinfer::replay::replay(signals, rules, out, std::cerr);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
