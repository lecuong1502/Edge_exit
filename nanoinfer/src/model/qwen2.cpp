#include "nanoinfer/model/qwen2.h"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

#include "nanoinfer/kernels/attention.h"
#include "nanoinfer/kernels/embedding.h"
#include "nanoinfer/kernels/gemv.h"
#include "nanoinfer/kernels/kv_store.h"
#include "nanoinfer/kernels/mlp.h"
#include "nanoinfer/kernels/residual_add.h"
#include "nanoinfer/kernels/rmsnorm.h"
#include "nanoinfer/kernels/rope.h"

namespace nanoinfer::model {

namespace {

using kernels::Bf16;
using kernels::kMaxRows;
using runtime::check_cuda;

constexpr cudaStream_t kStream = nullptr;

const Bf16* bf16(const DeviceTensor& t) { return reinterpret_cast<const Bf16*>(t.data); }

kernels::Linear linear(const DeviceTensor& weight, const DeviceTensor* bias = nullptr) {
  return {.weight = bf16(weight),
          .bias = bias != nullptr ? bf16(*bias) : nullptr,
          .in = static_cast<int>(weight.shape.at(1)),
          .out = static_cast<int>(weight.shape.at(0))};
}

kernels::MlpWeights mlp_weights(const Qwen2LayerWeights& w) {
  return {.gate = linear(w.gate_proj), .up = linear(w.up_proj), .down = linear(w.down_proj)};
}

kernels::AttentionShape attention_shape(const ModelConfig& c) {
  return {.heads = static_cast<int>(c.num_heads),
          .kv_heads = static_cast<int>(c.num_kv_heads),
          .head_dim = static_cast<int>(c.head_dim)};
}

// Element counts of every buffer, in one place so that the memory check matches the allocations.
struct Sizes {
  std::size_t kv, inv_freq, hidden, q, kv_row, mlp_scratch, attention_scratch, logits;

  Sizes(const ModelConfig& c, int capacity)
      : kv(std::size_t(c.num_layers) * 2 * capacity * c.kv_dim()),
        inv_freq(std::size_t(c.head_dim) / 2),
        hidden(std::size_t(kMaxRows) * c.hidden_size),
        q(std::size_t(kMaxRows) * c.q_dim()),
        kv_row(std::size_t(kMaxRows) * c.kv_dim()),
        mlp_scratch(2 * std::size_t(kMaxRows) * c.intermediate_size),
        attention_scratch(kernels::attention_scratch_size(attention_shape(c), kMaxRows, capacity)),
        logits(std::size_t(kMaxRows) * c.vocab_size) {}

  std::size_t bytes() const {
    const std::size_t bf16 = kv + 3 * hidden + 2 * q + 2 * kv_row + mlp_scratch;
    return bf16 * sizeof(Bf16) + (inv_freq + attention_scratch + logits) * sizeof(float) +
           3 * kMaxRows * sizeof(std::int32_t);
  }
};

void require(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument("Qwen2: " + what);
}

std::string mib(std::size_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

}  // namespace

std::size_t Qwen2::workspace_bytes(const ModelConfig& config, int capacity) {
  return Sizes(config, capacity).bytes();
}

Qwen2::Qwen2(Qwen2Weights weights, int capacity)
    : weights_(std::move(weights)), capacity_(capacity) {
  const ModelConfig& c = weights_.config;
  require(capacity >= 1 && capacity <= c.max_position_embeddings,
          "a capacity of " + std::to_string(capacity) + " tokens is outside [1, " +
              std::to_string(c.max_position_embeddings) + "]");
  const Sizes n(c, capacity);
  std::size_t free_bytes = 0, total_bytes = 0;
  check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
  if (n.bytes() > free_bytes) {
    throw std::runtime_error("a context of " + std::to_string(capacity) + " tokens needs " +
                             mib(n.bytes()) + " (KV cache " + mib(n.kv * sizeof(Bf16)) +
                             ") on top of the weights, but only " + mib(free_bytes) + " of " +
                             mib(total_bytes) + " is free; lower the maximum length");
  }
  kv_ = runtime::DeviceArray<Bf16>(n.kv);
  inv_freq_ = runtime::DeviceArray<float>(n.inv_freq);
  for (auto* a : {&ids_, &positions_, &slots_}) *a = runtime::DeviceArray<std::int32_t>(kMaxRows);
  for (auto* a : {&hidden_, &normed_, &out_}) *a = runtime::DeviceArray<Bf16>(n.hidden);
  for (auto* a : {&q_, &attn_}) *a = runtime::DeviceArray<Bf16>(n.q);
  for (auto* a : {&k_, &v_}) *a = runtime::DeviceArray<Bf16>(n.kv_row);
  mlp_scratch_ = runtime::DeviceArray<Bf16>(n.mlp_scratch);
  attention_scratch_ = runtime::DeviceArray<float>(n.attention_scratch);
  logits_ = runtime::DeviceArray<float>(n.logits);

  check_cuda(cudaMemset(slots_.get(), 0, slots_.bytes()), "cudaMemset");
  kernels::rope_inv_freq(c.rope_theta, static_cast<int>(c.head_dim), inv_freq_.get(), kStream);
}

void Qwen2::forward(std::span<const std::int32_t> ids, int first_position) {
  const ModelConfig& c = weights_.config;
  require(!ids.empty() && ids.size() <= kMaxRows,
          "forward() takes 1 to " + std::to_string(kMaxRows) + " tokens");
  const int rows = static_cast<int>(ids.size());
  require(first_position >= 0 && first_position <= capacity_ - rows,
          "positions " + std::to_string(first_position) + " to " +
              std::to_string(std::int64_t{first_position} + rows - 1) +
              " do not fit a capacity of " + std::to_string(capacity_) + " tokens");
  std::array<std::int32_t, kMaxRows> positions{};
  for (int r = 0; r < rows; ++r) {
    require(ids[r] >= 0 && ids[r] < c.vocab_size,
            "token " + std::to_string(ids[r]) + " is outside the vocabulary");
    positions[r] = first_position + r;
  }
  check_cuda(cudaMemcpy(ids_.get(), ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice),
             "copying token IDs");
  check_cuda(cudaMemcpy(positions_.get(), positions.data(), rows * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice),
             "copying positions");

  const int hidden = static_cast<int>(c.hidden_size);
  kernels::embedding(bf16(weights_.embed_tokens), static_cast<int>(c.vocab_size), hidden,
                     ids_.get(), rows, hidden_.get(), kStream);
  for (std::size_t layer = 0; layer < weights_.layers.size(); ++layer) {
    attention_block(layer, rows, first_position + rows);
    mlp_block(layer, rows);
  }
  kernels::rmsnorm(hidden_.get(), bf16(weights_.final_norm), hidden, rows,
                   static_cast<float>(c.rms_norm_eps), hidden_.get(), kStream);
  rows_ = rows;
}

void Qwen2::attention_block(std::size_t layer, int rows, int max_len) {
  const ModelConfig& c = weights_.config;
  const Qwen2LayerWeights& w = weights_.layers[layer];
  const kernels::AttentionShape shape = attention_shape(c);
  const int hidden = static_cast<int>(c.hidden_size), width = static_cast<int>(c.kv_dim());
  const std::size_t kv_size = static_cast<std::size_t>(capacity_) * width;
  Bf16* k_cache = kv_.get() + 2 * layer * kv_size;
  Bf16* v_cache = k_cache + kv_size;

  kernels::rmsnorm(hidden_.get(), bf16(w.input_norm), hidden, rows,
                   static_cast<float>(c.rms_norm_eps), normed_.get(), kStream);
  kernels::gemv(linear(w.q_proj, &w.q_bias), normed_.get(), rows, q_.get(), kStream);
  kernels::gemv(linear(w.k_proj, &w.k_bias), normed_.get(), rows, k_.get(), kStream);
  kernels::gemv(linear(w.v_proj, &w.v_bias), normed_.get(), rows, v_.get(), kStream);
  kernels::rope(q_.get(), positions_.get(), inv_freq_.get(), rows, shape.heads, shape.head_dim,
                q_.get(), kStream);
  kernels::rope(k_.get(), positions_.get(), inv_freq_.get(), rows, shape.kv_heads, shape.head_dim,
                k_.get(), kStream);
  // All rows are stored before attention runs; it ignores positions after each row's own.
  kernels::kv_store(k_.get(), width, slots_.get(), positions_.get(), rows, capacity_, k_cache,
                    kStream);
  kernels::kv_store(v_.get(), width, slots_.get(), positions_.get(), rows, capacity_, v_cache,
                    kStream);
  kernels::attention(shape, q_.get(), {.k = k_cache, .v = v_cache, .capacity = capacity_},
                     slots_.get(), positions_.get(), rows, max_len, attention_scratch_.get(),
                     attn_.get(), kStream);
  kernels::gemv(linear(w.o_proj), attn_.get(), rows, out_.get(), kStream);
  kernels::residual_add(hidden_.get(), out_.get(), hidden, rows, hidden_.get(), kStream);
}

void Qwen2::mlp_block(std::size_t layer, int rows) {
  const ModelConfig& c = weights_.config;
  const Qwen2LayerWeights& w = weights_.layers[layer];
  const int hidden = static_cast<int>(c.hidden_size);
  kernels::rmsnorm(hidden_.get(), bf16(w.post_attention_norm), hidden, rows,
                   static_cast<float>(c.rms_norm_eps), normed_.get(), kStream);
  kernels::mlp(mlp_weights(w), normed_.get(), rows, mlp_scratch_.get(), out_.get(), kStream);
  kernels::residual_add(hidden_.get(), out_.get(), hidden, rows, hidden_.get(), kStream);
}

const float* Qwen2::logits(int first_row, int rows) {
  require(first_row >= 0 && rows >= 1 && first_row <= rows_ - rows,
          "logits() asks for rows that the last forward() did not compute");
  kernels::gemv(linear(weights_.lm_head),
                hidden_.get() + static_cast<std::size_t>(first_row) * weights_.config.hidden_size,
                rows, logits_.get(), kStream);
  return logits_.get();
}

}  // namespace nanoinfer::model
