// The records of a signals directory (docs/SPEC.md §6.4): CUDA-free, built and tested by CI.
#include "nanoinfer/signals/signal_file.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanoinfer/io/json.h"

namespace {

using namespace nanoinfer::signals;
using Ids = std::vector<std::int32_t>;

std::string read(const std::string& name) {
  std::ifstream in(std::filesystem::path(EDGEEXIT_TEST_DATA_DIR) / "signals" / name,
                   std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

// The committed fixture is what replay reads (replay_test.cpp).
TEST(SignalJson, WritesTheRecordsOfTheSharedFixture) {
  using C = std::vector<Checkpoint>;
  using V = std::vector<SignalValue>;
  EXPECT_EQ(trace_index_json(0, 7, 40) + "\n" + trace_index_json(4, 7, 12) + "\n",
            read("trace_index.jsonl"));
  EXPECT_EQ(signal_json(0, 7, CheckpointKind::kEveryN, C{{8, 8}, {16, 16}, {24, 24}, {32, 32}},
                        V{Ids{4}, Ids{5, 1}, Ids{5, 1}, Ids{5, 1}}, {80, 80}) +
                "\n" +
                signal_json(4, 7, CheckpointKind::kEveryN, C{{8, 8}, {12, 12}}, V{Ids{5, 1}, Ids{}},
                            {40, 40}) +
                "\n",
            read("signals/dynasor@1.jsonl"));
  EXPECT_EQ(signal_json(0, 7, CheckpointKind::kStep, C{{10, 10}, {20, 20}, {30, 30}},
                        V{4.0f, 4.0f, 4.0f}, {12, 3}) +
                "\n" + signal_json(4, 7, CheckpointKind::kStep, C{}, V{}, {}) + "\n",
            read("signals/eat@1.jsonl"));
  EXPECT_EQ(signal_json(0, 7, CheckpointKind::kEveryToken, C{{1, 0}, {2, 0}, {3, 2}, {4, 2}},
                        V{0.1f, 0.2f, 0.3f, 0.7f}, {0, 4}) +
                "\n" +
                signal_json(4, 7, CheckpointKind::kEveryToken, C{{1, 0}, {2, 0}}, V{0.1f, 0.95f},
                            {0, 2}) +
                "\n",
            read("signals/rom@1.jsonl"));
}

TEST(SignalJson, RefusesValuesThatDoNotFit) {
  const std::vector<Checkpoint> two = {{1, 1}, {2, 2}};
  const auto write = [&](std::vector<SignalValue> values) {
    return signal_json(0, std::nullopt, CheckpointKind::kStep, two, values, {});
  };
  EXPECT_NO_THROW(write({1.0f, 2.0f}));
  EXPECT_THROW(write({1.0f}), std::invalid_argument);
  EXPECT_THROW(write({1.0f, Ids{3}}), std::invalid_argument);
  EXPECT_THROW(write({1.0f, std::numeric_limits<float>::quiet_NaN()}), nanoinfer::io::JsonError);
}

TEST(HiddenIndexJson, SaysWhereTheRowsOfATraceAre) {
  const std::vector<Checkpoint> c = {{3, 2}, {9, 8}};
  EXPECT_EQ(hidden_index_json(4, 7, CheckpointKind::kCue, c, 12, 1536),
            R"({"query_id":4,"seed":7,"checkpoint_kind":"cue","positions":[3,9],)"
            R"("exit_positions":[2,8],"first_row":12,"width":1536})");
}

}  // namespace
