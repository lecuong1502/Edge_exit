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
  std::vector<std::int32_t> order, slots(tokens, 1);
  std::vector<Bf16> k_rows, v_rows;
  for (int t = tokens - 1; t >= 0; --t) {
    order.push_back(t);
    for (const Bf16 b : slice(bf16(k), t * width, width)) k_rows.push_back(b);
    for (const Bf16 b : slice(bf16(v), t * width, width)) v_rows.push_back(b);
  }
  const DeviceBuffer<Bf16> d_k(k_rows), d_v(v_rows), d_q(bf16(q));
  const DeviceBuffer<std::int32_t> d_order(order), d_slots(slots);
  DeviceBuffer<Bf16> k_cache(2 * capacity * width), v_cache(2 * capacity * width);
  kv_store(d_k.get(), width, d_slots.get(), d_order.get(), tokens, capacity, k_cache.get(),
           nullptr);
  kv_store(d_v.get(), width, d_slots.get(), d_order.get(), tokens, capacity, v_cache.get(),
           nullptr);

  const DeviceBuffer<std::int32_t> position(i32(load(name + "/q_positions")));
  DeviceBuffer<float> scratch(attention_scratch_size(s, 1, tokens));
  DeviceBuffer<Bf16> y(q.numel());
  attention(s, d_q.get(), KvView{k_cache.get(), v_cache.get(), capacity}, d_slots.get(),
            position.get(), 1, tokens, scratch.get(), y.get(), nullptr);
  expect_close(load(name + "/o"), y.host());
}

TEST(KvStore, WritesOnlyTheGivenTokensAndNothingOutsideTheSlot) {
  constexpr int kWidth = 300, kCapacity = 4;
  const auto x = random_bf16(3 * kWidth, 40);
  const DeviceBuffer<Bf16> d_x(x);
  const DeviceBuffer<std::int32_t> slots(std::vector<std::int32_t>{1, 0, 0});
  const DeviceBuffer<std::int32_t> positions(std::vector<std::int32_t>{2, 4, -1});
  DeviceBuffer<Bf16> cache(2 * kCapacity * kWidth);
  auto want = cache.host();
  std::copy_n(x.begin(), kWidth, want.begin() + (kCapacity + 2) * kWidth);
  kv_store(d_x.get(), kWidth, slots.get(), positions.get(), 3, kCapacity, cache.get(), nullptr);
  EXPECT_TRUE(same_bits(cache.host(), want));  // Rows 1 and 2 are out of range: dropped.
}

}  // namespace
