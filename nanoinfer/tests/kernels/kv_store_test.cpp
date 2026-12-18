#include "nanoinfer/kernels/kv_store.h"

#include <gtest/gtest.h>

#include "kernels/support.h"
#include "nanoinfer/kernels/attention.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::attention;
using nanoinfer::kernels::attention_scratch_size;
using nanoinfer::kernels::AttentionShape;
using nanoinfer::kernels::kv_store;
using nanoinfer::kernels::KvSequence;
using nanoinfer::kernels::KvView;

using KvStoreGolden = GoldenKernel;

// Stores the golden keys and values token by token, in reverse order, into the second slot of a
// larger cache. Attention over that cache must then match the golden output.
TEST_F(KvStoreGolden, T1AttentionOverStoredTokensWithinTolerance) {
  const std::string name = "attention_decode";
  const auto q = load(name + "/q"), k = load(name + "/k"), v = load(name + "/v");
  const AttentionShape s{.heads = static_cast<int>(q.shape[1]),
                         .kv_heads = static_cast<int>(k.shape[1]),
                         .head_dim = static_cast<int>(q.shape[2])};
  const int tokens = static_cast<int>(k.shape[0]), capacity = tokens + 5;
  const int width = s.kv_heads * s.head_dim;
  const KvSequence second_slot{.own_first = capacity, .own_capacity = capacity};
  std::vector<std::int32_t> order;
  std::vector<Bf16> k_rows, v_rows;
  for (int t = tokens - 1; t >= 0; --t) {
    order.push_back(t);
    for (const Bf16 b : slice(bf16(k), t * width, width)) k_rows.push_back(b);
    for (const Bf16 b : slice(bf16(v), t * width, width)) v_rows.push_back(b);
  }
  const DeviceBuffer<Bf16> d_k(k_rows), d_v(v_rows), d_q(bf16(q));
  const DeviceBuffer<std::int32_t> d_order(order);
  const DeviceBuffer<KvSequence> seqs(std::vector(tokens, second_slot));
  DeviceBuffer<Bf16> k_cache(2 * capacity * width), v_cache(2 * capacity * width);
  kv_store(d_k.get(), width, seqs.get(), d_order.get(), tokens, k_cache.get(), nullptr);
  kv_store(d_v.get(), width, seqs.get(), d_order.get(), tokens, v_cache.get(), nullptr);

  const DeviceBuffer<std::int32_t> position(i32(load(name + "/q_positions")));
  DeviceBuffer<float> scratch(attention_scratch_size(s, 1, tokens));
  DeviceBuffer<Bf16> y(q.numel());
  attention(s, d_q.get(), KvView{k_cache.get(), v_cache.get()}, seqs.get(), position.get(), 1,
            tokens, scratch.get(), y.get(), nullptr);
  expect_close(load(name + "/o"), y.host());
}

// A side branch owns entries 4 and 5, for its tokens 3 and 4; tokens 0 to 2 are another
// sequence's.
TEST(KvStore, WritesOnlyIntoTheSequencesOwnEntries) {
  constexpr int kWidth = 300;
  const KvSequence branch{.shared_first = 0, .shared = 3, .own_first = 4, .own_capacity = 2};
  const KvSequence first{.own_first = 0, .own_capacity = 4};
  const auto x = random_bf16(6 * kWidth, 40);
  const DeviceBuffer<Bf16> d_x(x);
  const DeviceBuffer<KvSequence> seqs(
      std::vector<KvSequence>{branch, branch, branch, branch, first, first});
  // Kept: branch token 4 (entry 5) and first token 1 (entry 1). Dropped: a shared token, a token
  // past the branch's entries, and positions outside the first sequence.
  const DeviceBuffer<std::int32_t> positions(std::vector<std::int32_t>{4, 2, 5, -1, 1, 4});
  DeviceBuffer<Bf16> cache(6 * kWidth);
  auto want = cache.host();
  std::copy_n(x.begin(), kWidth, want.begin() + 5 * kWidth);
  std::copy_n(x.begin() + 4 * kWidth, kWidth, want.begin() + 1 * kWidth);
  kv_store(d_x.get(), kWidth, seqs.get(), positions.get(), 6, cache.get(), nullptr);
  EXPECT_TRUE(same_bits(cache.host(), want));
}

}  // namespace
