#include "nanoinfer/model/device_weights.h"

#include <cuda_runtime.h>

#include <set>
#include <stdexcept>
#include <utility>

#include "nanoinfer/device_array.h"
#include "nanoinfer/model/qwen2_weights.h"

namespace nanoinfer::model {

namespace {

constexpr std::size_t align_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }

}  // namespace

std::int64_t DeviceTensor::numel() const {
  std::int64_t n = 1;
  for (std::int64_t d : shape) n *= d;
  return n;
}

namespace {

// Where each tensor goes in the allocation, and its size. A missing or repeated name throws.
struct Layout {
  std::vector<std::pair<const io::TensorView*, std::size_t>> offsets;
  std::size_t total = 0;
};

Layout lay_out(const io::WeightSet& weights, std::span<const std::string> names) {
  Layout out;
  std::set<std::string_view> seen;
  for (const std::string& name : names) {
    if (!seen.insert(name).second) {
      throw std::runtime_error("DeviceWeights::upload: tensor '" + name + "' is listed twice");
    }
    const io::TensorView& t = weights.at(name);
    out.offsets.emplace_back(&t, out.total);
    out.total = align_up(out.total + t.data.size(), DeviceWeights::kAlignment);
  }
  return out;
}

}  // namespace

std::size_t DeviceWeights::bytes_needed(const io::WeightSet& weights,
                                        std::span<const std::string> names) {
  return lay_out(weights, names).total;
}

DeviceWeights DeviceWeights::upload(const io::WeightSet& weights,
                                    std::span<const std::string> names) {
  // Lay out every tensor first, so a missing name fails before any device work.
  const auto [plan, total] = lay_out(weights, names);

  DeviceWeights out;
  if (total == 0) return out;
  require_free_memory(total, "loading the weights");
  void* base = nullptr;
  check_cuda(cudaMalloc(&base, total), "cudaMalloc(" + std::to_string(total) + " bytes)");
  out.base_ = static_cast<std::byte*>(base);
  out.bytes_ = total;
  check_cuda(cudaMemset(base, 0, total), "cudaMemset");  // Zero padding, for reproducible bytes.

  for (const auto& [t, offset] : plan) {
    // The source is the mapped file; a pageable copy is fine at load time.
    check_cuda(
        cudaMemcpy(out.base_ + offset, t->data.data(), t->data.size(), cudaMemcpyHostToDevice),
        "cudaMemcpy of '" + t->name + "'");
    out.tensors_.emplace(t->name, DeviceTensor{.dtype = t->dtype,
                                               .shape = t->shape,
                                               .data = out.base_ + offset,
                                               .bytes = t->data.size()});
  }
  return out;
}

void DeviceWeights::release() {
  if (base_ != nullptr) cudaFree(base_);  // Errors here cannot be reported from a destructor.
  base_ = nullptr;
  bytes_ = 0;
  tensors_.clear();
}

DeviceWeights::~DeviceWeights() { release(); }

DeviceWeights::DeviceWeights(DeviceWeights&& other) noexcept
    : base_(std::exchange(other.base_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      tensors_(std::move(other.tensors_)) {}

DeviceWeights& DeviceWeights::operator=(DeviceWeights&& other) noexcept {
  if (this != &other) {
    release();
    base_ = std::exchange(other.base_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
    tensors_ = std::move(other.tensors_);
  }
  return *this;
}

const DeviceTensor& DeviceWeights::at(std::string_view name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::out_of_range("no device tensor '" + std::string(name) + "'");
  }
  return it->second;
}

namespace {

// The tensors a Qwen2 model uploads, in order, after checking the files against its config.
std::vector<std::string> qwen2_upload_names(const ModelConfig& config, const io::WeightSet& files) {
  check_qwen2_weights(config, files, io::DType::kBF16);
  std::vector<std::string> names;
  for (const TensorSpec& spec : qwen2_tensor_specs(config)) names.push_back(spec.name);
  return names;
}

}  // namespace

std::size_t qwen2_weight_bytes(const std::filesystem::path& model_dir) {
  const io::WeightSet files = io::WeightSet::open(model_dir);
  return DeviceWeights::bytes_needed(files,
                                     qwen2_upload_names(load_model_config(model_dir), files));
}

Qwen2Weights load_qwen2(const std::filesystem::path& model_dir) {
  Qwen2Weights w;
  w.config = load_model_config(model_dir);
  const io::WeightSet files = io::WeightSet::open(model_dir);
  w.storage = DeviceWeights::upload(files, qwen2_upload_names(w.config, files));

  const auto& s = w.storage;
  w.embed_tokens = s.at("model.embed_tokens.weight");
  for (std::int64_t i = 0; i < w.config.num_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    w.layers.push_back(Qwen2LayerWeights{
        .input_norm = s.at(p + "input_layernorm.weight"),
        .q_proj = s.at(p + "self_attn.q_proj.weight"),
        .q_bias = s.at(p + "self_attn.q_proj.bias"),
        .k_proj = s.at(p + "self_attn.k_proj.weight"),
        .k_bias = s.at(p + "self_attn.k_proj.bias"),
        .v_proj = s.at(p + "self_attn.v_proj.weight"),
        .v_bias = s.at(p + "self_attn.v_proj.bias"),
        .o_proj = s.at(p + "self_attn.o_proj.weight"),
        .post_attention_norm = s.at(p + "post_attention_layernorm.weight"),
        .gate_proj = s.at(p + "mlp.gate_proj.weight"),
        .up_proj = s.at(p + "mlp.up_proj.weight"),
        .down_proj = s.at(p + "mlp.down_proj.weight"),
    });
  }
  w.final_norm = s.at("model.norm.weight");
  w.lm_head = w.config.tie_word_embeddings ? w.embed_tokens : s.at("lm_head.weight");
  return w;
}

}  // namespace nanoinfer::model
