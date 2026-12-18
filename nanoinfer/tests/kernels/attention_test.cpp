#include "nanoinfer/kernels/attention.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "kernels/support.h"

namespace {

using namespace nanoinfer::test_support;
using nanoinfer::kernels::attention;
using nanoinfer::kernels::attention_scratch_size;
using nanoinfer::kernels::AttentionShape;
using nanoinfer::kernels::kMaxRows;
using nanoinfer::kernels::KvSequence;
using nanoinfer::kernels::KvView;
using nanoinfer::kernels::to_float;

struct Cache {
  Cache(const std::vector<Bf16>& keys, const std::vector<Bf16>& values, int tokens)
      : k(keys), v(values), capacity(tokens) {}
  DeviceBuffer<Bf16> k, v;
  int capacity;
  KvView view() const { return {k.get(), v.get()}; }
};

// Rows of sequences that each have their own `capacity` rows of the cache, one after the other.
std::vector<KvSequence> in_slots(const std::vector<std::int32_t>& slots, int capacity) {
  std::vector<KvSequence> out;
  for (const int slot : slots)
    out.push_back({.own_first = slot * capacity, .own_capacity = capacity});
  return out;
}

std::vector<Bf16> run(const AttentionShape& s, const std::vector<Bf16>& q, const KvView& kv,
                      const std::vector<KvSequence>& sequences,
                      const std::vector<std::int32_t>& positions, int max_len) {
  const int rows = static_cast<int>(positions.size());
  const DeviceBuffer<Bf16> d_q(q);
  const DeviceBuffer<KvSequence> d_seqs(sequences);
  const DeviceBuffer<std::int32_t> d_pos(positions);
  DeviceBuffer<float> scratch(attention_scratch_size(s, rows, max_len));
  DeviceBuffer<Bf16> y(q.size());
  attention(s, d_q.get(), kv, d_seqs.get(), d_pos.get(), rows, max_len, scratch.get(), y.get(),
            nullptr);
  return y.host();
}

std::vector<Bf16> run(const AttentionShape& s, const std::vector<Bf16>& q, const Cache& kv,
                      const std::vector<std::int32_t>& slots,
                      const std::vector<std::int32_t>& positions, int max_len) {
  return run(s, q, kv.view(), in_slots(slots, kv.capacity), positions, max_len);
}

class AttentionGolden : public GoldenKernel, public ::testing::WithParamInterface<const char*> {};

TEST_P(AttentionGolden, T1WithinTolerance) {
  const std::string name = GetParam();
  const auto q = load(name + "/q"), k = load(name + "/k"), v = load(name + "/v");
  const AttentionShape s{.heads = static_cast<int>(q.shape[1]),
                         .kv_heads = static_cast<int>(k.shape[1]),
                         .head_dim = static_cast<int>(q.shape[2])};
  EXPECT_FLOAT_EQ(static_cast<float>(attr(name, "scale")), 1.0f / std::sqrt(float(s.head_dim)));
  const int tokens = static_cast<int>(k.shape[0]);
  const Cache kv(bf16(k), bf16(v), tokens);
  const auto positions = i32(load(name + "/q_positions"));
  const std::vector<std::int32_t> slots(positions.size(), 0);
  expect_close(load(name + "/o"), run(s, bf16(q), kv, slots, positions, tokens));
}

INSTANTIATE_TEST_SUITE_P(Cases, AttentionGolden,
                         ::testing::Values("attention_prefill", "attention_decode"),
                         [](const auto& info) { return std::string(info.param); });

// Synthetic caches of two sequences, long enough to span many token chunks.
class Attention : public ::testing::TestWithParam<AttentionShape> {
 protected:
  static constexpr int kSlots = 2, kCapacity = 700;

  void SetUp() override {
    const std::size_t n = std::size_t{kSlots} * kCapacity * s_.kv_heads * s_.head_dim;
    k_ = random_bf16(n, 20, 1.5f);
    v_ = random_bf16(n, 21);
    kv_.emplace(k_, v_, kCapacity);
  }

  // One row in double precision, straight from the definition.
  std::vector<double> reference(const Bf16* q, int slot, int position) const {
    const int group = s_.heads / s_.kv_heads, d = s_.head_dim;
    std::vector<double> out(static_cast<std::size_t>(s_.heads) * d);
    for (int h = 0; h < s_.heads; ++h) {
      auto at = [&](int t) {
        return ((std::size_t(slot) * kCapacity + t) * s_.kv_heads + h / group) * d;
      };
      std::vector<double> score(position + 1);
      for (int t = 0; t <= position; ++t) {
        for (int i = 0; i < d; ++i)
          score[t] += double{to_float(q[h * d + i])} * to_float(k_[at(t) + i]);
        score[t] /= std::sqrt(double(d));
      }
      const double top = *std::max_element(score.begin(), score.end());
      double total = 0;
      for (double& x : score) total += x = std::exp(x - top);
      for (int t = 0; t <= position; ++t) {
        for (int i = 0; i < d; ++i) out[h * d + i] += score[t] / total * to_float(v_[at(t) + i]);
      }
    }
    return out;
  }

  std::size_t row_size() const { return static_cast<std::size_t>(s_.heads) * s_.head_dim; }

  const AttentionShape s_ = GetParam();
  std::vector<Bf16> k_, v_;
  std::optional<Cache> kv_;
};

TEST_P(Attention, MatchesAReferenceAtEveryLength) {
  // Around the edges of a 64-token chunk, and many chunks.
  const std::vector<std::int32_t> positions = {0, 1, 62, 63, 64, 127, 128, 300, 699};
  std::vector<std::int32_t> slots;
  for (std::size_t r = 0; r < positions.size(); ++r) slots.push_back(static_cast<int>(r % 2));
  const auto q = random_bf16(positions.size() * row_size(), 22, 1.5f);
  const auto y = to_floats(run(s_, q, *kv_, slots, positions, kCapacity));
  for (std::size_t r = 0; r < positions.size(); ++r) {
    const auto want = reference(&q[r * row_size()], slots[r], positions[r]);
    for (std::size_t i = 0; i < want.size(); ++i) {
      // BF16 keeps 8 bits: half an ulp is at most |y|/256; 1e-5 covers the FP32 arithmetic.
      ASSERT_NEAR(y[r * row_size() + i], want[i], std::abs(want[i]) / 256 + 1e-5)
          << "position " << positions[r] << ", element " << i;
    }
  }
}

// ADR-0003, and SPEC §4.4: sixteen prompt positions at once give the bits of sixteen decode steps,
// whatever length bound (and so grid) each call uses.
TEST_P(Attention, PrefillRowsEqualSingleDecodeSteps) {
  std::vector<std::int32_t> positions, slots(kMaxRows, 1);
  for (int r = 0; r < kMaxRows; ++r) positions.push_back(250 + r);  // Crosses a chunk edge.
  const auto q = random_bf16(kMaxRows * row_size(), 23, 1.5f);
  const auto all = run(s_, q, *kv_, slots, positions, kCapacity);
  for (int r = 0; r < kMaxRows; ++r) {
    const auto one =
        run(s_, slice(q, r * row_size(), row_size()), *kv_, {1}, {positions[r]}, positions[r] + 1);
    EXPECT_TRUE(same_bits(one, slice(all, r * row_size(), row_size()))) << "row " << r;
  }
}

TEST_P(Attention, APositionBeyondTheLengthBoundGivesNan) {
  const auto q = random_bf16(2 * row_size(), 24);
  const auto y = to_floats(run(s_, q, *kv_, {0, 0}, {99, 100}, 100));
  for (std::size_t i = 0; i < y.size(); ++i) {
    ASSERT_EQ(std::isnan(y[i]), i >= row_size()) << i;
  }
}

// A side branch reads its first `shared` tokens from slot 0 and the rest from rows past both slots.
// It must give the bits of the same tokens stored in one piece, wherever the fork falls in a chunk.
TEST_P(Attention, AForkedSequenceGivesTheBitsOfTheSameTokensInOnePiece) {
  const std::size_t token = static_cast<std::size_t>(s_.kv_heads) * s_.head_dim;
  constexpr int kOwn = 200;
  const auto own_k = random_bf16(kOwn * token, 25, 1.5f), own_v = random_bf16(kOwn * token, 26);
  auto with_own = [&](const std::vector<Bf16>& slots, const std::vector<Bf16>& own) {
    std::vector<Bf16> out = slots;
    out.insert(out.end(), own.begin(), own.end());
    return out;
  };
  const Cache forked_kv(with_own(k_, own_k), with_own(v_, own_v), kCapacity);
  for (const int shared : {64, 100, 1}) {
    auto in_one_piece = [&](const std::vector<Bf16>& slots, const std::vector<Bf16>& own) {
      std::vector<Bf16> out(slots.begin(), slots.begin() + shared * token);
      out.insert(out.end(), own.begin(), own.end());
      return out;
    };
    const int length = shared + kOwn;
    const Cache whole(in_one_piece(k_, own_k), in_one_piece(v_, own_v), length);
    const KvSequence fork{
        .shared_first = 0, .shared = shared, .own_first = kSlots * kCapacity, .own_capacity = kOwn};
    const std::vector<std::int32_t> positions = {0,   shared - 1, shared,    shared + 1,
                                                 127, 128,        length - 1};
    const auto q = random_bf16(positions.size() * row_size(), 27, 1.5f);
    const auto got =
        run(s_, q, forked_kv.view(), std::vector(positions.size(), fork), positions, length);
    const auto want =
        run(s_, q, whole, std::vector<std::int32_t>(positions.size(), 0), positions, length);
    EXPECT_TRUE(same_bits(got, want)) << "shared " << shared;
  }
}

TEST_P(Attention, APositionPastItsOwnRowsGivesNan) {
  const KvSequence fork{.shared_first = 0, .shared = 10, .own_first = kCapacity, .own_capacity = 5};
  const auto q = random_bf16(2 * row_size(), 28);
  const auto y = to_floats(run(s_, q, kv_->view(), {fork, fork}, {14, 15}, 100));
  for (std::size_t i = 0; i < y.size(); ++i) {
    ASSERT_EQ(std::isnan(y[i]), i >= row_size()) << i;
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes, Attention,
                         ::testing::Values(AttentionShape{12, 2, 128},  // R1-Distill-Qwen-1.5B
                                           AttentionShape{16, 8, 128},  // Qwen3-1.7B
                                           AttentionShape{4, 4, 32}),   // No grouping
                         [](const auto& info) {
                           return std::to_string(info.param.heads) + "x" +
                                  std::to_string(info.param.kv_heads) + "x" +
                                  std::to_string(info.param.head_dim);
                         });

TEST(AttentionArgs, RefusesUnsupportedShapes) {
  DeviceBuffer<Bf16> b(16);
  DeviceBuffer<std::int32_t> i(16);
  DeviceBuffer<KvSequence> seqs(16);
  DeviceBuffer<float> f(16);
  auto call = [&](AttentionShape s, int rows, int max_len) {
    attention(s, b.get(), KvView{b.get(), b.get()}, seqs.get(), i.get(), rows, max_len, f.get(),
              b.get(), nullptr);
  };
  EXPECT_THROW(call({6, 4, 32}, 1, 8), std::invalid_argument);  // Heads do not group evenly.
  EXPECT_THROW(call({4, 4, 20}, 1, 8), std::invalid_argument);  // head_dim.
  EXPECT_THROW(call({4, 4, 32}, kMaxRows + 1, 8), std::invalid_argument);
  EXPECT_THROW(call({4, 4, 32}, 1, 0), std::invalid_argument);  // No length.
}

}  // namespace
