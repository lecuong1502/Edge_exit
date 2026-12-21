// CUDA graphs (docs/SPEC.md §4.3): launching a captured graph gives the bits of launching its
// kernels one by one, for any rows, positions, and sequences (label "gpu").
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

#include "nanoinfer/device_array.h"
#include "nanoinfer/model/causal_lm.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/kv_cache.h"
#include "support/fake_model.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::check_cuda;
using nanoinfer::kernels::Bf16;
using nanoinfer::model::CausalLm;
using nanoinfer::model::load_model;
using nanoinfer::runtime::KvCache;
using nanoinfer::runtime::KvCacheSize;
using Launch = nanoinfer::model::CausalLm::Launch;

constexpr int kMaxLength = 512;  // The model's maximum positions.
const KvCacheSize kCacheSize{
    .sequences = 3, .capacity = kMaxLength, .branches = 1, .branch_capacity = 32};

std::vector<std::int32_t> prompt(int n, int salt) {
  std::vector<std::int32_t> ids(n);
  for (int i = 0; i < n; ++i) ids[i] = (7 * i + salt) % 100;
  return ids;
}

// The bits a forward() call left: hidden states and logits of every row.
struct Bits {
  std::vector<std::uint16_t> hidden;
  std::vector<std::uint32_t> logits;
  bool operator==(const Bits&) const = default;
};

template <typename Host, typename Device>
std::vector<Host> read(const Device* device, std::size_t n) {
  static_assert(sizeof(Host) == sizeof(Device));
  std::vector<Host> host(n);
  check_cuda(cudaMemcpy(host.data(), device, n * sizeof(Host), cudaMemcpyDeviceToHost), "reading");
  return host;
}

// A model and its own cache.
struct Engine {
  Engine(const std::filesystem::path& dir, Launch launch)
      : model(load_model(dir), kMaxLength, launch), cache(model.config(), kCacheSize) {}

  Bits forward(std::span<const CausalLm::Token> tokens) { return forward(cache, tokens); }
  Bits forward(KvCache& c, std::span<const CausalLm::Token> tokens) {
    model.forward(c, tokens);
    const int rows = static_cast<int>(tokens.size());
    const auto& config = model.config();
    return {read<std::uint16_t>(model.hidden(), std::size_t(rows) * config.hidden_size),
            read<std::uint32_t>(model.logits(0, rows), std::size_t(rows) * config.vocab_size)};
  }
  Bits prefill(KvCache::Sequence s, std::span<const std::int32_t> ids) {
    return prefill(cache, s, ids);
  }
  Bits prefill(KvCache& c, KvCache::Sequence s, std::span<const std::int32_t> ids) {
    Bits last;
    for (std::size_t first = 0; first < ids.size(); first += 16) {
      const auto n = std::min<std::size_t>(16, ids.size() - first);
      std::vector<CausalLm::Token> tokens;
      for (std::size_t r = 0; r < n; ++r) {
        tokens.push_back({s, ids[first + r], static_cast<int>(first + r)});
      }
      last = forward(c, tokens);
    }
    return last;
  }

  CausalLm model;
  KvCache cache;
};

class CudaGraphs : public ::testing::Test {
 protected:
  CudaGraphs()
      : dir_(write_runnable_qwen2("graphs_model")),
        graphs_(dir_, Launch::kCudaGraphs),
        direct_(dir_, Launch::kDirect) {}

  // Runs the same call on both engines and expects the same bits.
  void expect_same(std::span<const CausalLm::Token> tokens) {
    ASSERT_TRUE(graphs_.forward(tokens) == direct_.forward(tokens)) << "rows " << tokens.size();
  }

  std::filesystem::path dir_;
  Engine graphs_, direct_;
};

TEST_F(CudaGraphs, LaunchingAGraphGivesTheBitsOfDirectLaunches) {
  // Prompts across the first length bucket, in calls of 16 and fewer rows.
  for (const auto& [seq, n] : {std::pair{0, 300}, std::pair{1, 5}, std::pair{2, 40}}) {
    const auto ids = prompt(n, seq);
    const KvCache::Sequence s = graphs_.cache.main(seq);
    ASSERT_TRUE(graphs_.prefill(s, ids) == direct_.prefill(s, ids)) << "sequence " << seq;
  }
  const KvCache::Sequence branch = graphs_.cache.fork(graphs_.cache.main(1), 4);
  ASSERT_EQ(direct_.cache.fork(direct_.cache.main(1), 4).index, branch.index);

  // Decode steps of a static batch whose rows change, with a side branch, up to the last position
  // the model takes.
  int p0 = 300, p1 = 5, p2 = 40, pb = 5;
  for (int step = 0; p0 < kMaxLength; ++step) {
    std::vector<CausalLm::Token> tokens;
    tokens.push_back({graphs_.cache.main(0), (3 * step) % 100, p0++});
    if (step % 3 != 2) tokens.push_back({graphs_.cache.main(1), (5 * step) % 100, p1++});
    if (step < 20) tokens.push_back({branch, (11 * step) % 100, pb++});
    if (step % 2 == 1) tokens.push_back({graphs_.cache.main(2), (13 * step) % 100, p2++});
    if (step % 4 == 3) std::swap(tokens.front(), tokens.back());
    expect_same(tokens);
  }
}

TEST_F(CudaGraphs, CapturesOneGraphPerRowCountAndLengthBucketOfDecodeSteps) {
  EXPECT_EQ(graphs_.model.cuda_graph_count(), 0u);
  graphs_.prefill(graphs_.cache.main(0), prompt(3, 0));  // 3 rows of one sequence: direct.
  EXPECT_EQ(graphs_.model.cuda_graph_count(), 0u);
  for (int p = 3; p < 256; ++p) {  // 1 row, bucket 256.
    const CausalLm::Token t{graphs_.cache.main(0), 1, p};
    graphs_.forward(std::span(&t, 1));
  }
  EXPECT_EQ(graphs_.model.cuda_graph_count(), 1u);
  const CausalLm::Token t{graphs_.cache.main(0), 1, 256};  // 1 row, bucket 512.
  graphs_.forward(std::span(&t, 1));
  EXPECT_EQ(graphs_.model.cuda_graph_count(), 2u);
  const CausalLm::Token two[] = {{graphs_.cache.main(0), 1, 257}, {graphs_.cache.main(1), 1, 0}};
  graphs_.forward(two);  // 2 rows, bucket 512.
  EXPECT_EQ(graphs_.model.cuda_graph_count(), 3u);

  const CausalLm::Token d{direct_.cache.main(0), 1, 0};
  direct_.forward(std::span(&d, 1));
  EXPECT_EQ(direct_.model.cuda_graph_count(), 0u);
}

TEST_F(CudaGraphs, CapturesEveryGraphUpToARowCountUpFront) {
  graphs_.model.capture_graphs(graphs_.cache, 3);
  EXPECT_EQ(graphs_.model.cuda_graph_count(), 6u);  // 1 to 3 rows, buckets 256 and 512.
  std::array<int, 3> next{};                        // Each sequence's next position.
  for (int step = 0; next[0] < 300; ++step) {
    std::vector<CausalLm::Token> tokens;
    for (int i = 0; i <= step % 3; ++i) tokens.push_back({graphs_.cache.main(i), i, next[i]++});
    graphs_.forward(tokens);
  }
  EXPECT_EQ(graphs_.model.cuda_graph_count(), 6u);

  EXPECT_EQ(direct_.model.capture_graphs(direct_.cache, 3), 0u);
  EXPECT_EQ(direct_.model.cuda_graph_count(), 0u);
}

// A graph holds the cache's device pointers, so it must not run on another cache. Were it to run,
// the step meant for `other` would read and write the first cache.
TEST_F(CudaGraphs, AnotherCacheGetsItsOwnGraphs) {
  auto prefill_and_step = [&](KvCache& c, KvCache& c_direct, int salt) {
    const auto ids = prompt(20, salt);
    ASSERT_TRUE(graphs_.prefill(c, c.main(0), ids) ==
                direct_.prefill(c_direct, c_direct.main(0), ids));
    const CausalLm::Token step{c.main(0), 3, 20};
    ASSERT_TRUE(graphs_.forward(c, std::span(&step, 1)) ==
                direct_.forward(c_direct, std::span(&step, 1)));
  };
  prefill_and_step(graphs_.cache, direct_.cache, 1);
  KvCache other(graphs_.model.config(), kCacheSize);
  KvCache other_direct(direct_.model.config(), kCacheSize);
  prefill_and_step(other, other_direct, 2);

  const CausalLm::Token next{graphs_.cache.main(0), 4, 21};
  expect_same(std::span(&next, 1));
}

TEST(CudaGraphBucket, IsTheSmallestPowerOfTwoFromTwoHundredFiftySixUpToTheMaximum) {
  EXPECT_EQ(CausalLm::graph_bucket(1, 512), 256);
  EXPECT_EQ(CausalLm::graph_bucket(256, 512), 256);
  EXPECT_EQ(CausalLm::graph_bucket(257, 512), 512);
  EXPECT_EQ(CausalLm::graph_bucket(300, 400), 400);
  EXPECT_EQ(CausalLm::graph_bucket(5000, 32768), 8192);
  EXPECT_EQ(CausalLm::graph_bucket(32768, 32768), 32768);
  EXPECT_EQ(CausalLm::graph_bucket(100, 100), 100);
}

}  // namespace
