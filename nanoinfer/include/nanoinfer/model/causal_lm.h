#pragma once

// The decoder graph of Qwen2 and Qwen3, with BF16 activations and BF16, FP8, W4, or W3 linear
// layers: tokens of one sequence in, hidden states and logits out. The model's config says which
// parts it has: Qwen2 has biases on Q, K, and V, and Qwen3 has QK-norm instead.
//
// Keys and values live in a runtime::KvCache, so the same model serves main sequences and their
// side branches. Prefill and decode are the same call with a different number of tokens, and give
// the same bits (docs/SPEC.md §4.4). One call can also take a token of each sequence of a static
// batch, each at its own position, and a row's results never depend on the other rows.
//
// Work runs on the model's own stream, which synchronizes with the legacy default stream, so
// cudaMemcpy() of a result waits for the call that made it. By default a decode step, a forward()
// whose tokens are each of a different sequence, launches a CUDA graph captured once per row count
// and length bucket (graph_bucket()); it gives the bits of launching each kernel. Prefill, with
// several tokens of one sequence, launches each kernel (docs/SPEC.md §4.3).

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <utility>
#include <vector>

#include "nanoinfer/device_array.h"
#include "nanoinfer/kernels/kernel.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/device_weights.h"
#include "nanoinfer/runtime/cuda_graph.h"
#include "nanoinfer/runtime/kv_cache.h"

namespace nanoinfer::model {

class CausalLm {
 public:
  // How forward() launches its kernels. Both give the same bits.
  enum class Launch {
    kCudaGraphs,  // Decode steps launch a captured graph per row count and length bucket.
    kDirect,      // Every call launches each kernel, as when capturing a graph.
  };

  // Device memory of the buffers a model with this config needs for positions below max_length.
  static std::size_t workspace_bytes(const ModelConfig& config, int max_length);

  // The length bucket of a forward() whose largest position + 1 is `length`, for a model made for
  // `max_length` positions: the smallest power of two that is at least `length` and at least 256,
  // or max_length if that is smaller. Attention's grid covers the bucket; blocks past a row's
  // position do nothing, so the bucket changes no bit.
  static int graph_bucket(int length, int max_length);

  // Allocates every intermediate buffer for positions below `max_length`, so that nothing is
  // allocated while running. Throws std::invalid_argument if max_length exceeds the model's
  // maximum positions, and std::runtime_error, naming the sizes, if the device lacks memory.
  CausalLm(ModelWeights weights, int max_length, Launch launch = Launch::kCudaGraphs);

  // One token of one sequence, at its position.
  struct Token {
    runtime::KvCache::Sequence sequence;
    std::int32_t id = 0;
    int position = 0;
  };

  // Runs 1 to kMaxRows tokens, row r being tokens[r], and writes their keys and values into
  // `cache`. The tokens of one sequence must be one run of consecutive positions, in order, and
  // each run must be a write that KvCache::check_write() accepts (going back to an earlier position
  // restarts from there). Throws std::invalid_argument, running nothing, on a token outside the
  // vocabulary, a position at or past max_length, a cache made for another model, a sequence
  // whose tokens are not one run, or a write the cache refuses.
  void forward(runtime::KvCache& cache, std::span<const Token> tokens);

  // forward() on consecutive tokens of sequence `s`, the first at position `first_position`.
  void forward(runtime::KvCache& cache, runtime::KvCache::Sequence s,
               std::span<const std::int32_t> ids, int first_position);

  // Results of the last forward(), one row per token, valid until the next call. Device pointers.
  const kernels::Bf16* hidden() const { return hidden_.get(); }  // After the final norm.
  // Runs the LM head on `rows` rows from `first_row`: FP32 [rows, vocab]. Prefill needs only the
  // last row, so the LM head is not part of forward().
  const float* logits(int first_row, int rows);

  // From the next forward() on, also keeps the hidden states of these layers, for hidden(layer).
  // Layers are numbered as Hugging Face's hidden_states: 0 is the embeddings, k the output of
  // decoder layer k, and num_layers the last one's after the final norm, which is hidden(). Changes
  // no result. Drops the graphs captured so far. Throws std::invalid_argument on a layer outside
  // [0, num_layers], and std::runtime_error if the device lacks memory.
  void keep_hidden(std::span<const int> layers);
  // The kept hidden states of `layer`, one row per token of the last forward(). A device pointer.
  // Throws std::invalid_argument if the layer is not kept.
  const kernels::Bf16* hidden(int layer) const;

  const ModelConfig& config() const { return weights_.config; }
  int max_length() const { return max_length_; }

  // Captures, for `cache`, the graph of every decode step of 1 to `rows` rows and every length
  // bucket up to max_length(), unless they exist, so that running needs no more device memory. A
  // decode step captures its graph if it is missing. Returns how much free device memory fell
  // meanwhile, which the driver counts in pages, so small graphs may show 0 (always 0 with
  // Launch::kDirect). Throws std::invalid_argument if rows is outside
  // [1, kMaxRows] or the cache is for another model, and std::runtime_error if the device lacks
  // memory for a graph.
  std::size_t capture_graphs(runtime::KvCache& cache, int rows);

  // CUDA graphs captured so far for the current cache. Using another cache drops them, since a
  // graph holds the cache's device pointers.
  std::size_t cuda_graph_count() const { return graphs_.size(); }

 private:
  void require_cache_fits(const runtime::KvCache& cache) const;
  // Every kernel of forward() after the inputs are on the device, for rows whose largest
  // position + 1 is at most max_len.
  void run_kernels(runtime::KvCache& cache, int rows, int max_len);
  void attention_block(runtime::KvCache& cache, std::size_t layer, int rows, int max_len);
  void mlp_block(std::size_t layer, int rows);
  void copy_if_kept(int layer, int rows);  // hidden_, if keep_hidden() asked for this layer.
  // The graph of run_kernels(cache, rows, graph_bucket(max_len)), captured if it is new.
  const runtime::CudaGraph& graph(runtime::KvCache& cache, int rows, int max_len);

  runtime::Stream stream_;
  ModelWeights weights_;
  int max_length_ = 0;
  Launch launch_mode_;
  int rows_ = 0;                                              // Of the last forward().
  std::map<std::pair<int, int>, runtime::CudaGraph> graphs_;  // By (rows, length bucket).
  std::vector<const kernels::Bf16*> graph_cache_;             // Keys and values of each layer.

  std::map<int, DeviceArray<kernels::Bf16>> kept_;  // By layer: [kMaxRows, hidden_size].

  DeviceArray<float> inv_freq_;
  DeviceArray<std::int32_t> ids_, positions_;   // [kMaxRows]
  DeviceArray<kernels::KvSequence> sequences_;  // [kMaxRows]: where each row's sequence is.

  // Per row: the hidden state, its normalized copy, queries, keys, values, the attention output,
  // and a sublayer's output.
  DeviceArray<kernels::Bf16> hidden_, normed_, q_, k_, v_, attn_, out_, mlp_scratch_;
  DeviceArray<float> attention_scratch_, logits_;
};

}  // namespace nanoinfer::model
