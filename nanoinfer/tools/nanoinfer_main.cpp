// nanoinfer: command-line entry point of the engine (docs/SPEC.md §5).
// Subcommands generate, signals, answers, and run are added by later milestones.
#include "nanoinfer/device.h"
#include "nanoinfer/version.h"

#include <exception>
#include <iostream>
#include <string_view>

namespace {

constexpr std::string_view kUsage =
    "usage: nanoinfer <command>\n"
    "\n"
    "commands:\n"
    "  device      print CUDA device 0 and check that it is supported (sm_89)\n"
    "  --version   print the version\n";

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
  if (argc != 2) {
    std::cerr << kUsage;
    return 2;
  }
  const std::string_view command = argv[1];
  try {
    if (command == "--version") {
      std::cout << "nanoinfer " << nanoinfer::version() << "\n";
      return 0;
    }
    if (command == "device") {
      return cmd_device();
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  std::cerr << "error: unknown command '" << command << "'\n" << kUsage;
  return 2;
}
