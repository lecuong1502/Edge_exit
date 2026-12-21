#include "nanoinfer/model/device_weights.h"

#include <cuda_runtime.h>

#include <set>
#include <stdexcept>
#include <utility>

#include "nanoinfer/device_array.h"
#include "nanoinfer/model/weight_specs.h"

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

std::size_t spec_bytes(const TensorSpec& spec) {
  std::size_t n = io::dtype_size(spec.dtype);
  for (std::int64_t d : spec.shape) n *= static_cast<std::size_t>(d);
  return n;
}

// Where each tensor goes in the allocation, and its size. A repeated name throws.
struct Layout {
  std::vector<std::size_t> offsets;
  std::size_t total = 0;
};

Layout lay_out(std::span<const TensorSpec> specs) {
  Layout out;
  std::set<std::string_view> seen;
  for (const TensorSpec& spec : specs) {
    if (!seen.insert(spec.name).second) {
      throw std::runtime_error("tensor '" + spec.name + "' listed twice for upload");
    }
    out.offsets.push_back(out.total);
    out.total = align_up(out.total + spec_bytes(spec), DeviceWeights::kAlignment);
  }
  return out;
}

}  // namespace

std::size_t DeviceWeights::bytes_needed(std::span<const TensorSpec> specs) {
  return lay_out(specs).total;
}

DeviceWeights DeviceWeights::upload(std::span<const TensorSpec> specs, const Source& source) {
  const Layout plan = lay_out(specs);

  DeviceWeights out;
  if (plan.total == 0) return out;
  require_free_memory(plan.total, "loading the weights");
  void* base = nullptr;
  check_cuda(cudaMalloc(&base, plan.total), "cudaMalloc(" + std::to_string(plan.total) + " bytes)");
  out.base_ = static_cast<std::byte*>(base);
  out.bytes_ = plan.total;
  check_cuda(cudaMemset(base, 0, plan.total), "cudaMemset");  // Zero padding: reproducible bytes.

  for (std::size_t i = 0; i < specs.size(); ++i) {
    const TensorSpec& spec = specs[i];
    const std::span<const std::byte> data = source(spec);
    if (data.size() != spec_bytes(spec)) {
      throw std::runtime_error("tensor '" + spec.name + "' has " + std::to_string(data.size()) +
                               " bytes, expected " + std::to_string(spec_bytes(spec)));
    }
    std::byte* to = out.base_ + plan.offsets[i];
    // The source is often the mapped file; a pageable copy is fine at load time.
    check_cuda(cudaMemcpy(to, data.data(), data.size(), cudaMemcpyHostToDevice),
               "cudaMemcpy of '" + spec.name + "'");
    out.tensors_.emplace(
        spec.name,
        DeviceTensor{.dtype = spec.dtype, .shape = spec.shape, .data = to, .bytes = data.size()});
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

LinearWeights linear_weights(const DeviceWeights& s, const ModelConfig& c, const std::string& layer,
                             bool bias) {
  LinearWeights w;
  w.format = c.weight_format;
  switch (c.weight_format) {
    case WeightFormat::kBf16:
      w.weight = s.at(layer + ".weight");
      break;
    case WeightFormat::kW4:
    case WeightFormat::kW4ZeroPoints:
      w.weight = s.at(layer + ".weight_packed");
      w.scales = s.at(layer + std::string(kW4GroupsSuffix));
      break;
    case WeightFormat::kW3:
      w.weight = s.at(layer + ".weight_packed");
      w.scales = s.at(layer + ".weight_scale");
      break;
    case WeightFormat::kFp8:
      w.weight = s.at(layer + ".weight");
      w.scales = s.at(layer + ".weight_scale");
      break;
  }
  if (bias) w.bias = s.at(layer + ".bias");
  return w;
}

}  // namespace

std::size_t model_weight_bytes(const std::filesystem::path& model_dir) {
  const ModelConfig config = load_model_config(model_dir);
  check_weight_files(config, io::WeightSet::open(model_dir));
  return DeviceWeights::bytes_needed(device_tensor_specs(config));
}

ModelWeights load_model(const std::filesystem::path& model_dir) {
  ModelWeights w;
  w.config = load_model_config(model_dir);
  const io::WeightSet files = io::WeightSet::open(model_dir);
  check_weight_files(w.config, files);
  std::vector<kernels::W4Group> groups;  // Of the W4 layer being uploaded.
  w.storage = DeviceWeights::upload(
      device_tensor_specs(w.config), [&](const TensorSpec& spec) -> std::span<const std::byte> {
        if (spec.name.ends_with(kW4GroupsSuffix)) {
          groups = w4_groups(files, spec.name.substr(0, spec.name.size() - kW4GroupsSuffix.size()));
          return std::as_bytes(std::span(groups));
        }
        if (spec.dtype == io::DType::kF8E4M3) check_fp8_weight(files.at(spec.name), spec.name);
        return files.at(spec.name).data;
      });

  const auto& s = w.storage;
  w.embed_tokens = s.at("model.embed_tokens.weight");
  for (std::int64_t i = 0; i < w.config.num_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    auto linear = [&](const char* layer, bool bias = false) {
      return linear_weights(s, w.config, p + layer, bias);
    };
    const bool qkv_bias = w.config.attention_bias;
    auto qk_norm = [&](const char* name) {
      return w.config.qk_norm ? std::optional(s.at(p + name)) : std::nullopt;
    };
    w.layers.push_back(LayerWeights{
        .input_norm = s.at(p + "input_layernorm.weight"),
        .q_proj = linear("self_attn.q_proj", qkv_bias),
        .k_proj = linear("self_attn.k_proj", qkv_bias),
        .v_proj = linear("self_attn.v_proj", qkv_bias),
        .o_proj = linear("self_attn.o_proj"),
        .q_norm = qk_norm("self_attn.q_norm.weight"),
        .k_norm = qk_norm("self_attn.k_norm.weight"),
        .post_attention_norm = s.at(p + "post_attention_layernorm.weight"),
        .gate_proj = linear("mlp.gate_proj"),
        .up_proj = linear("mlp.up_proj"),
        .down_proj = linear("mlp.down_proj"),
    });
  }
  w.final_norm = s.at("model.norm.weight");
  w.lm_head = w.config.tie_word_embeddings ? w.embed_tokens : s.at("lm_head.weight");
  return w;
}

}  // namespace nanoinfer::model
