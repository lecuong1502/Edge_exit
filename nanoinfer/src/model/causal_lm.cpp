#include "nanoinfer/model/causal_lm.h"

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "nanoinfer/kernels/attention.h"
#include "nanoinfer/kernels/embedding.h"
#include "nanoinfer/kernels/gemv.h"
#include "nanoinfer/kernels/kv_store.h"
#include "nanoinfer/kernels/linear.h"
#include "nanoinfer/kernels/mlp.h"
#include "nanoinfer/kernels/residual_add.h"
#include "nanoinfer/kernels/rmsnorm.h"
#include "nanoinfer/kernels/rope.h"

namespace nanoinfer::model {

namespace {

using kernels::Bf16;
using kernels::kMaxRows;

// The smallest length bucket: shorter sequences share one graph per row count.
constexpr int kMinGraphLength = 256;

const Bf16* bf16(const DeviceTensor& t) { return reinterpret_cast<const Bf16*>(t.data); }

kernels::AnyLinear linear(const LinearWeights& w) {
  const Bf16* bias = w.bias ? bf16(*w.bias) : nullptr;
  const int out = static_cast<int>(w.weight.shape.at(0));
  auto words = [&] { return reinterpret_cast<const std::uint32_t*>(w.weight.data); };
  auto grouped_inputs = [&] {
    return static_cast<int>(w.scales->shape.at(1)) * kernels::kIntGroupSize;
  };
  switch (w.format) {
    case WeightFormat::kBf16:
      return kernels::Linear{.weight = bf16(w.weight),
                             .bias = bias,
                             .in = static_cast<int>(w.weight.shape.at(1)),
                             .out = out};
    case WeightFormat::kW4:
    case WeightFormat::kW4ZeroPoints:
      return kernels::W4Linear{.weight = words(),
                               .groups = reinterpret_cast<const kernels::W4Group*>(w.scales->data),
                               .bias = bias,
                               .in = grouped_inputs(),
                               .out = out};
    case WeightFormat::kW3:
      return kernels::W3Linear{.weight = words(),
                               .scales = bf16(*w.scales),
                               .bias = bias,
                               .in = grouped_inputs(),
                               .out = out};
    case WeightFormat::kFp8:
      return kernels::Fp8Linear{.weight = reinterpret_cast<const kernels::Fp8*>(w.weight.data),
                                .scales = bf16(*w.scales),
                                .bias = bias,
                                .in = static_cast<int>(w.weight.shape.at(1)),
                                .out = out};
  }
  throw std::logic_error("unknown weight format");
}

kernels::MlpWeights mlp_weights(const LayerWeights& w) {
  return {.gate = linear(w.gate_proj), .up = linear(w.up_proj), .down = linear(w.down_proj)};
}

kernels::AttentionShape attention_shape(const ModelConfig& c) {
  return {.heads = static_cast<int>(c.num_heads),
          .kv_heads = static_cast<int>(c.num_kv_heads),
          .head_dim = static_cast<int>(c.head_dim)};
}

// Element counts of every buffer, in one place so that the memory check matches the allocations.
struct Sizes {
  std::size_t inv_freq, hidden, q, kv_row, mlp_scratch, attention_scratch, logits;

  Sizes(const ModelConfig& c, int max_length)
      : inv_freq(std::size_t(c.head_dim) / 2),
        hidden(std::size_t(kMaxRows) * c.hidden_size),
        q(std::size_t(kMaxRows) * c.q_dim()),
        kv_row(std::size_t(kMaxRows) * c.kv_dim()),
        mlp_scratch(kernels::mlp_scratch_size(static_cast<int>(c.hidden_size),
                                              static_cast<int>(c.intermediate_size),
                                              c.weight_format == WeightFormat::kFp8, kMaxRows)),
        attention_scratch(
            kernels::attention_scratch_size(attention_shape(c), kMaxRows, max_length)),
        logits(std::size_t(kMaxRows) * c.vocab_size) {}

  std::size_t bytes() const {
    const std::size_t bf16 = 3 * hidden + 2 * q + 2 * kv_row + mlp_scratch;
    return bf16 * sizeof(Bf16) + (inv_freq + attention_scratch + logits) * sizeof(float) +
           kMaxRows * (2 * sizeof(std::int32_t) + sizeof(kernels::KvSequence));
  }
};

void require(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument("CausalLm: " + what);
}

}  // namespace

std::size_t CausalLm::workspace_bytes(const ModelConfig& config, int max_length) {
  return Sizes(config, max_length).bytes();
}

int CausalLm::graph_bucket(int length, int max_length) {
  const auto bucket = std::bit_ceil(static_cast<unsigned>(std::max(length, kMinGraphLength)));
  return static_cast<int>(std::min<unsigned>(bucket, static_cast<unsigned>(max_length)));
}

CausalLm::CausalLm(ModelWeights weights, int max_length, Launch launch)
    : weights_(std::move(weights)), max_length_(max_length), launch_mode_(launch) {
  const ModelConfig& c = weights_.config;
  require(max_length >= 1 && max_length <= c.max_position_embeddings,
          "a length of " + std::to_string(max_length) + " tokens is outside [1, " +
              std::to_string(c.max_position_embeddings) + "]");
  const Sizes n(c, max_length);
  require_free_memory(n.bytes(),
                      "the working buffers for " + std::to_string(max_length) + " tokens");
  inv_freq_ = DeviceArray<float>(n.inv_freq);
  for (auto* a : {&ids_, &positions_}) *a = DeviceArray<std::int32_t>(kMaxRows);
  sequences_ = DeviceArray<kernels::KvSequence>(kMaxRows);
  for (auto* a : {&hidden_, &normed_, &out_}) *a = DeviceArray<Bf16>(n.hidden);
  for (auto* a : {&q_, &attn_}) *a = DeviceArray<Bf16>(n.q);
  for (auto* a : {&k_, &v_}) *a = DeviceArray<Bf16>(n.kv_row);
  mlp_scratch_ = DeviceArray<Bf16>(n.mlp_scratch);
  attention_scratch_ = DeviceArray<float>(n.attention_scratch);
  logits_ = DeviceArray<float>(n.logits);

  kernels::rope_inv_freq(c.rope_theta, static_cast<int>(c.head_dim), inv_freq_.get(),
                         stream_.get());
}

void CausalLm::forward(runtime::KvCache& cache, runtime::KvCache::Sequence s,
                       std::span<const std::int32_t> ids, int first_position) {
  require(!ids.empty() && ids.size() <= kMaxRows,
          "forward() takes 1 to " + std::to_string(kMaxRows) + " tokens");
  std::array<Token, kMaxRows> tokens{};
  for (std::size_t r = 0; r < ids.size(); ++r) {
    tokens[r] = {.sequence = s, .id = ids[r], .position = first_position + static_cast<int>(r)};
  }
  forward(cache, std::span(tokens).first(ids.size()));
}

void CausalLm::require_cache_fits(const runtime::KvCache& cache) const {
  const ModelConfig& c = weights_.config;
  require(cache.layers() == c.num_layers && cache.width() == c.kv_dim(),
          "the KV cache was made for another model");
}

std::size_t CausalLm::capture_graphs(runtime::KvCache& cache, int rows) {
  require_cache_fits(cache);
  require(rows >= 1 && rows <= kMaxRows,
          "graphs are for 1 to " + std::to_string(kMaxRows) + " rows, not " + std::to_string(rows));
  if (launch_mode_ != Launch::kCudaGraphs) return 0;
  std::size_t free_before = 0, free_after = 0, total = 0;
  check_cuda(cudaMemGetInfo(&free_before, &total), "cudaMemGetInfo");
  for (int r = 1; r <= rows; ++r) {
    for (int length = graph_bucket(1, max_length_);;
         length = graph_bucket(length + 1, max_length_)) {
      graph(cache, r, length);
      if (length == max_length_) break;
    }
  }
  check_cuda(cudaMemGetInfo(&free_after, &total), "cudaMemGetInfo");
  return free_before > free_after ? free_before - free_after : 0;
}

void CausalLm::forward(runtime::KvCache& cache, std::span<const Token> tokens) {
  const ModelConfig& c = weights_.config;
  require_cache_fits(cache);
  require(!tokens.empty() && tokens.size() <= kMaxRows,
          "forward() takes 1 to " + std::to_string(kMaxRows) + " tokens");
  const int rows = static_cast<int>(tokens.size());

  // The runs of consecutive positions, one per sequence.
  struct Run {
    runtime::KvCache::Sequence s;
    int first, count;
  };
  std::array<Run, kMaxRows> runs{};
  std::array<int, kMaxRows> run_of_row{};
  int run_count = 0, max_len = 0;
  std::array<std::int32_t, kMaxRows> ids{}, positions{};
  for (int r = 0; r < rows; ++r) {
    const Token& t = tokens[r];
    require(t.id >= 0 && t.id < c.vocab_size,
            "token " + std::to_string(t.id) + " is outside the vocabulary");
    require(t.position >= 0 && t.position < max_length_,
            "position " + std::to_string(t.position) + " does not fit a length of " +
                std::to_string(max_length_) + " tokens");
    Run* last = run_count > 0 ? &runs[run_count - 1] : nullptr;
    if (last != nullptr && last->s.index == t.sequence.index &&
        last->s.generation == t.sequence.generation && t.position == last->first + last->count) {
      ++last->count;
    } else {
      for (int i = 0; i < run_count; ++i) {
        require(runs[i].s.index != t.sequence.index,
                "the tokens of sequence " + std::to_string(t.sequence.index) +
                    " are not one run of consecutive positions");
      }
      runs[run_count++] = {t.sequence, t.position, 1};
    }
    run_of_row[r] = run_count - 1;
    ids[r] = t.id;
    positions[r] = t.position;
    max_len = std::max(max_len, t.position + 1);
  }
  std::array<kernels::KvSequence, kMaxRows> run_layout{}, sequences{};
  try {
    for (int i = 0; i < run_count; ++i) {
      run_layout[i] = cache.check_write(runs[i].s, runs[i].first, runs[i].count);
    }
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("CausalLm: ") + e.what());
  }
  for (int r = 0; r < rows; ++r) sequences[r] = run_layout[run_of_row[r]];

  check_cuda(
      cudaMemcpy(ids_.get(), ids.data(), rows * sizeof(std::int32_t), cudaMemcpyHostToDevice),
      "copying token IDs");
  check_cuda(cudaMemcpy(positions_.get(), positions.data(), rows * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice),
             "copying positions");
  check_cuda(cudaMemcpy(sequences_.get(), sequences.data(), rows * sizeof(kernels::KvSequence),
                        cudaMemcpyHostToDevice),
             "copying where the sequences are");

  const bool decode_step = run_count == rows;  // Each token is of a different sequence.
  if (launch_mode_ == Launch::kCudaGraphs && decode_step) {
    graph(cache, rows, max_len).launch(stream_.get());
  } else {
    run_kernels(cache, rows, max_len);
  }
  rows_ = rows;
  for (int i = 0; i < run_count; ++i) {  // Only once every kernel has been launched.
    cache.write(runs[i].s, runs[i].first, runs[i].count);
  }
}

const runtime::CudaGraph& CausalLm::graph(runtime::KvCache& cache, int rows, int max_len) {
  const std::size_t layers = weights_.layers.size();
  bool same_cache = graph_cache_.size() == 2 * layers;
  for (std::size_t l = 0; same_cache && l < layers; ++l) {
    same_cache = graph_cache_[2 * l] == cache.keys(l) && graph_cache_[2 * l + 1] == cache.values(l);
  }
  if (!same_cache) {
    graphs_.clear();
    graph_cache_.clear();
    for (std::size_t l = 0; l < layers; ++l) {
      graph_cache_.push_back(cache.keys(l));
      graph_cache_.push_back(cache.values(l));
    }
  }
  const int length = graph_bucket(max_len, max_length_);
  const auto [it, fresh] = graphs_.try_emplace({rows, length});
  if (fresh) {
    try {
      it->second =
          runtime::CudaGraph::capture(stream_.get(), [&] { run_kernels(cache, rows, length); });
    } catch (...) {
      graphs_.erase(it);
      throw;
    }
  }
  return it->second;
}

void CausalLm::run_kernels(runtime::KvCache& cache, int rows, int max_len) {
  const ModelConfig& c = weights_.config;
  const int hidden = static_cast<int>(c.hidden_size);
  kernels::embedding(bf16(weights_.embed_tokens), static_cast<int>(c.vocab_size), hidden,
                     ids_.get(), rows, hidden_.get(), stream_.get());
  copy_if_kept(0, rows);
  const std::size_t layers = weights_.layers.size();
  for (std::size_t layer = 0; layer < layers; ++layer) {
    attention_block(cache, layer, rows, max_len);
    mlp_block(layer, rows);
    if (layer + 1 < layers) copy_if_kept(static_cast<int>(layer) + 1, rows);
  }
  kernels::rmsnorm(hidden_.get(), bf16(weights_.final_norm), hidden, rows,
                   static_cast<float>(c.rms_norm_eps), hidden_.get(), stream_.get());
  copy_if_kept(static_cast<int>(layers), rows);
}

void CausalLm::keep_hidden(std::span<const int> layers) {
  const int last = static_cast<int>(weights_.layers.size());
  std::map<int, DeviceArray<Bf16>> kept;
  for (const int layer : layers) {
    require(layer >= 0 && layer <= last, "hidden states of layer " + std::to_string(layer) +
                                             ", but the model has 0 to " + std::to_string(last));
    kept[layer] = DeviceArray<Bf16>(hidden_.size());
  }
  graphs_.clear();  // They copy to the old buffers, or not at all.
  kept_ = std::move(kept);
}

const Bf16* CausalLm::hidden(int layer) const {
  const auto it = kept_.find(layer);
  require(it != kept_.end(), "the hidden states of layer " + std::to_string(layer) +
                                 " are not kept; see keep_hidden()");
  return it->second.get();
}

void CausalLm::copy_if_kept(int layer, int rows) {
  const auto it = kept_.find(layer);
  if (it == kept_.end()) return;
  check_cuda(cudaMemcpyAsync(it->second.get(), hidden_.get(),
                             std::size_t(rows) * weights_.config.hidden_size * sizeof(Bf16),
                             cudaMemcpyDeviceToDevice, stream_.get()),
             "keeping the hidden states of layer " + std::to_string(layer));
}

void CausalLm::attention_block(runtime::KvCache& cache, std::size_t layer, int rows, int max_len) {
  const ModelConfig& c = weights_.config;
  const LayerWeights& w = weights_.layers[layer];
  const kernels::AttentionShape shape = attention_shape(c);
  const int hidden = static_cast<int>(c.hidden_size), width = static_cast<int>(c.kv_dim());
  Bf16* k_cache = cache.keys(layer);
  Bf16* v_cache = cache.values(layer);

  kernels::rmsnorm(hidden_.get(), bf16(w.input_norm), hidden, rows,
                   static_cast<float>(c.rms_norm_eps), normed_.get(), stream_.get());
  // One input for all three, which nothing else reads.
  kernels::quantize_input(linear(w.q_proj), normed_.get(), rows, stream_.get());
  kernels::gemv(linear(w.q_proj), normed_.get(), rows, q_.get(), stream_.get());
  kernels::gemv(linear(w.k_proj), normed_.get(), rows, k_.get(), stream_.get());
  kernels::gemv(linear(w.v_proj), normed_.get(), rows, v_.get(), stream_.get());
  // QK-norm: each head's queries and keys are a row of their own.
  auto qk_norm = [&](const std::optional<DeviceTensor>& weight, Bf16* x, int heads) {
    if (!weight) return;
    kernels::rmsnorm(x, bf16(*weight), shape.head_dim, rows * heads,
                     static_cast<float>(c.rms_norm_eps), x, stream_.get());
  };
  qk_norm(w.q_norm, q_.get(), shape.heads);
  qk_norm(w.k_norm, k_.get(), shape.kv_heads);
  kernels::rope(q_.get(), positions_.get(), inv_freq_.get(), rows, shape.heads, shape.head_dim,
                q_.get(), stream_.get());
  kernels::rope(k_.get(), positions_.get(), inv_freq_.get(), rows, shape.kv_heads, shape.head_dim,
                k_.get(), stream_.get());
  // All rows are stored before attention runs; it ignores positions after each row's own.
  kernels::kv_store(k_.get(), width, sequences_.get(), positions_.get(), rows, k_cache,
                    stream_.get());
  kernels::kv_store(v_.get(), width, sequences_.get(), positions_.get(), rows, v_cache,
                    stream_.get());
  kernels::attention(shape, q_.get(), {.k = k_cache, .v = v_cache}, sequences_.get(),
                     positions_.get(), rows, max_len, attention_scratch_.get(), attn_.get(),
                     stream_.get());
  kernels::quantize_input(linear(w.o_proj), attn_.get(), rows, stream_.get());
  kernels::gemv(linear(w.o_proj), attn_.get(), rows, out_.get(), stream_.get());
  kernels::residual_add(hidden_.get(), out_.get(), hidden, rows, hidden_.get(), stream_.get());
}

void CausalLm::mlp_block(std::size_t layer, int rows) {
  const ModelConfig& c = weights_.config;
  const LayerWeights& w = weights_.layers[layer];
  const int hidden = static_cast<int>(c.hidden_size);
  kernels::rmsnorm(hidden_.get(), bf16(w.post_attention_norm), hidden, rows,
                   static_cast<float>(c.rms_norm_eps), normed_.get(), stream_.get());
  kernels::mlp(mlp_weights(w), normed_.get(), rows, mlp_scratch_.get(), out_.get(), stream_.get());
  kernels::residual_add(hidden_.get(), out_.get(), hidden, rows, hidden_.get(), stream_.get());
}

const float* CausalLm::logits(int first_row, int rows) {
  require(first_row >= 0 && rows >= 1 && first_row <= rows_ - rows,
          "logits() asks for rows that the last forward() did not compute");
  const ModelConfig& c = weights_.config;
  const kernels::Linear lm_head{.weight = bf16(weights_.lm_head),
                                .bias = nullptr,
                                .in = static_cast<int>(c.hidden_size),
                                .out = static_cast<int>(c.vocab_size)};
  kernels::gemv(lm_head, hidden_.get() + static_cast<std::size_t>(first_row) * c.hidden_size, rows,
                logits_.get(), stream_.get());
  return logits_.get();
}

}  // namespace nanoinfer::model
