#pragma once

// The static KV cache of one model (docs/SPEC.md §4.3): rows for the main sequences, and scratch
// rows for side branches, all allocated once, at BF16.
//
// A side branch forked after a position of a main sequence reads that sequence's rows up to the
// fork, and writes only to its own scratch rows (nanoinfer/kernels/kv_layout.h). It never changes
// the main sequence, which can go on decoding while the branch lives. Discarding the branch
// returns its rows.
//
// The cache also checks every write before Qwen2::forward() runs it: positions must follow on from
// what the sequence holds, stay within its rows, and leave the prefix of every live branch alone.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "nanoinfer/device_array.h"
#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/kernels/kv_layout.h"
#include "nanoinfer/model/config.h"

namespace nanoinfer::runtime {

struct KvCacheSize {
  int sequences = 1;        // Main sequences.
  int capacity = 0;         // Tokens of each main sequence.
  int branches = 0;         // Side branches that can be live at once.
  int branch_capacity = 0;  // Tokens of each side branch after its prefix.
};

class KvCache {
 public:
  // A main sequence or a side branch. A branch's handle stops working when it is discarded, even
  // if its rows go to a new branch.
  struct Sequence {
    int index = 0;  // Main sequences first, then branches.
    std::uint32_t generation = 0;
  };

  // Device memory the cache allocates for `size`. Throws std::invalid_argument as the constructor.
  static std::size_t bytes(const model::ModelConfig& config, const KvCacheSize& size);

  // Throws std::invalid_argument on a size that is not positive (branches may be 0) or has more
  // rows than an int can count, and std::runtime_error, naming the sizes, if the device lacks
  // memory.
  KvCache(const model::ModelConfig& config, const KvCacheSize& size);

  // Main sequence i. Throws std::invalid_argument if there is no such sequence.
  Sequence main(int i) const;

  // Starts a side branch that shares positions 0 to fork_position (the last prefix token) of
  // main sequence `parent`; its first own token is at fork_position + 1. Throws
  // std::invalid_argument if `parent` is not a main sequence or has not written fork_position, and
  // std::runtime_error if every branch is live.
  Sequence fork(Sequence parent, int fork_position);

  // Returns the branch's rows. Throws std::invalid_argument if `branch` is not a live branch.
  void discard(Sequence branch);

  // Checks that `rows` tokens may be written to `s` from `first_position`, records them, and
  // returns where s's tokens are. Writing an earlier position again truncates the sequence there.
  // Throws std::invalid_argument, without recording anything, on a handle that is not live, a gap
  // after the last token, a position shared with a branch's parent or past the sequence's rows,
  // or a write to a main sequence at or before the fork of one of its live branches.
  kernels::KvSequence write(Sequence s, int first_position, int rows);

  int length(Sequence s) const;    // Tokens held, including a branch's shared prefix.
  int capacity(Sequence s) const;  // The largest position + 1 that s can reach.
  int max_length() const;          // The largest position + 1 that any sequence can reach.

  int layers() const { return layers_; }
  int width() const { return width_; }     // kv_heads * head_dim.
  kernels::Bf16* keys(std::size_t layer);  // [rows, width]
  kernels::Bf16* values(std::size_t layer);

 private:
  struct Slot {
    kernels::KvSequence where;
    int length = 0;
    int parent = -1;  // For a live branch: the index of its main sequence.
    bool live = false;
    std::uint32_t generation = 0;
  };

  Slot& slot(Sequence s);
  const Slot& slot(Sequence s) const;

  int layers_, width_;
  KvCacheSize size_;
  std::size_t rows_;
  std::vector<Slot> slots_;
  DeviceArray<kernels::Bf16> data_;  // [layers, {K, V}, rows, width]
};

}  // namespace nanoinfer::runtime
