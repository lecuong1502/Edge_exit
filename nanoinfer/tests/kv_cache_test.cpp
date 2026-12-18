// The KV cache's bookkeeping: fork, discard, and the checks on every write (label "gpu").
#include "nanoinfer/runtime/kv_cache.h"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <string>

#include "nanoinfer/model/config.h"
#include "support/fake_qwen2.h"

namespace {

using nanoinfer::kernels::KvSequence;
using nanoinfer::model::load_model_config;
using nanoinfer::model::ModelConfig;
using nanoinfer::runtime::KvCache;
using nanoinfer::runtime::KvCacheSize;
using nanoinfer::test_support::write_runnable_qwen2;

class KvCacheTest : public ::testing::Test {
 protected:
  static constexpr KvCacheSize kSize{
      .sequences = 2, .capacity = 64, .branches = 2, .branch_capacity = 8};
  const ModelConfig config_ = load_model_config(write_runnable_qwen2("kv_cache"));
  KvCache cache_{config_, kSize};
};

TEST_F(KvCacheTest, AllocatesEveryRowOfEveryLayer) {
  const std::size_t entries = 2 * 64 + 2 * 8;
  EXPECT_EQ(KvCache::bytes(config_, kSize),
            config_.num_layers * 2 * entries * config_.kv_dim() * 2);
  EXPECT_EQ(cache_.layers(), config_.num_layers);
  EXPECT_EQ(cache_.width(), config_.kv_dim());
  EXPECT_EQ(cache_.keys(0) + entries * cache_.width(), cache_.values(0));
  EXPECT_EQ(cache_.values(0) + entries * cache_.width(), cache_.keys(1));
  EXPECT_EQ(cache_.allocated_bytes(), KvCache::bytes(config_, kSize));
}

TEST_F(KvCacheTest, ABranchReadsItsParentsPrefixAndWritesItsOwnEntries) {
  const auto main = cache_.main(1);
  EXPECT_EQ(cache_.check_write(main, 0, 10), (KvSequence{0, 0, 64, 64}));
  cache_.write(main, 0, 10);
  EXPECT_EQ(cache_.length(main), 10);
  const auto branch = cache_.fork(main, 6);
  EXPECT_EQ(cache_.length(branch), 7);
  EXPECT_EQ(cache_.capacity(main), 64);
  EXPECT_EQ(cache_.capacity(branch), 7 + 8);
  EXPECT_EQ(cache_.check_write(branch, 7, 3), (KvSequence{64, 7, 128, 8}));
  cache_.write(branch, 7, 3);
  EXPECT_EQ(cache_.length(branch), 10);
  const auto second = cache_.fork(main, 9);
  EXPECT_EQ(cache_.check_write(second, 10, 8), (KvSequence{64, 10, 136, 8}));
  cache_.write(second, 10, 8);
}

TEST_F(KvCacheTest, RefusesAGapOrAPositionPastTheRows) {
  const auto main = cache_.main(0);
  EXPECT_THROW(cache_.write(main, 1, 1), std::invalid_argument);  // Position 0 is missing.
  EXPECT_THROW(cache_.write(main, 0, 65), std::invalid_argument);
  EXPECT_THROW(cache_.write(main, -1, 1), std::invalid_argument);
  EXPECT_THROW(cache_.write(main, 0, 0), std::invalid_argument);
  EXPECT_EQ(cache_.length(main), 0);  // A refused write records nothing.
  cache_.write(main, 0, 64);
  const auto branch = cache_.fork(main, 63);
  EXPECT_THROW(cache_.write(branch, 63, 1), std::invalid_argument);  // The parent's token.
  EXPECT_THROW(cache_.write(branch, 65, 1), std::invalid_argument);  // A gap.
  EXPECT_THROW(cache_.write(branch, 64, 9), std::invalid_argument);  // Past its 8 entries.
  cache_.write(branch, 64, 8);
}

TEST_F(KvCacheTest, ForksOnlyFromAWrittenPositionOfAMainSequence) {
  const auto main = cache_.main(0);
  cache_.write(main, 0, 5);
  EXPECT_THROW(cache_.fork(main, 5), std::invalid_argument);
  EXPECT_THROW(cache_.fork(main, -1), std::invalid_argument);
  const auto branch = cache_.fork(main, 4);
  EXPECT_THROW(cache_.fork(branch, 4), std::invalid_argument);
  EXPECT_THROW(cache_.main(2), std::invalid_argument);
}

TEST_F(KvCacheTest, TheParentCanGoOnButNotRewriteALiveBranchsPrefix) {
  const auto main = cache_.main(0);
  cache_.write(main, 0, 10);
  const auto branch = cache_.fork(main, 5);
  EXPECT_THROW(cache_.write(main, 5, 1), std::invalid_argument);
  EXPECT_THROW(cache_.write(main, 0, 1), std::invalid_argument);
  cache_.write(main, 10, 1);
  cache_.write(main, 6, 1);  // After the fork: the branch never reads it.
  EXPECT_EQ(cache_.length(main), 7);
  cache_.write(cache_.main(1), 0, 1);  // Another sequence is not affected.
  cache_.discard(branch);
  cache_.write(main, 0, 1);
}

TEST_F(KvCacheTest, ADiscardedBranchsEntriesGoToTheNextForkAndItsHandleStopsWorking) {
  const auto main = cache_.main(0);
  cache_.write(main, 0, 10);
  const auto a = cache_.fork(main, 1);
  const auto b = cache_.fork(main, 2);
  EXPECT_THROW(cache_.fork(main, 3), std::runtime_error);  // Both branches are live.
  cache_.discard(a);
  EXPECT_THROW(cache_.discard(a), std::invalid_argument);
  EXPECT_THROW(cache_.write(a, 2, 1), std::invalid_argument);
  const auto c = cache_.fork(main, 3);
  EXPECT_EQ(c.index, a.index);
  EXPECT_THROW(cache_.write(a, 2, 1), std::invalid_argument);  // Not c's handle.
  EXPECT_THROW(cache_.length(a), std::invalid_argument);
  EXPECT_EQ(cache_.check_write(c, 4, 1).own_first, 128);
  EXPECT_THROW(cache_.discard(main), std::invalid_argument);
  cache_.discard(b);
  cache_.discard(c);
}

TEST_F(KvCacheTest, CheckingAWriteRecordsNothing) {
  const auto main = cache_.main(0);
  EXPECT_EQ(cache_.check_write(main, 0, 10), (KvSequence{0, 0, 0, 64}));
  EXPECT_EQ(cache_.length(main), 0);
  EXPECT_THROW((void)cache_.check_write(main, 1, 1), std::invalid_argument);
}

TEST_F(KvCacheTest, ACacheWithoutBranchesSaysSoWhenAskedToFork) {
  KvCache cache(config_, {.capacity = 8});
  cache.write(cache.main(0), 0, 4);
  try {
    cache.fork(cache.main(0), 3);
    FAIL();
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("no side branches"), std::string::npos) << e.what();
  }
}

TEST_F(KvCacheTest, RefusesImpossibleSizes) {
  for (const KvCacheSize size :
       {KvCacheSize{.sequences = 0, .capacity = 8}, KvCacheSize{.sequences = 1, .capacity = 0},
        KvCacheSize{.sequences = 1, .capacity = 8, .branches = -1},
        KvCacheSize{.sequences = 1, .capacity = 8, .branches = 1},
        KvCacheSize{.sequences = 3, .capacity = 1 << 30}}) {
    EXPECT_THROW(KvCache::bytes(config_, size), std::invalid_argument);
    EXPECT_THROW(KvCache(config_, size), std::invalid_argument);
  }
}

TEST_F(KvCacheTest, RefusesASizeTheDeviceCannotHoldAndSaysHowMuchItNeeds) {
  const KvCacheSize size{.sequences = 1, .capacity = 1 << 30};
  try {
    KvCache cache(config_, size);
    FAIL() << "allocated " << KvCache::bytes(config_, size) << " bytes";
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    EXPECT_NE(what.find("KV cache"), std::string::npos) << what;
    EXPECT_NE(what.find("MiB"), std::string::npos) << what;
  }
}

}  // namespace
