#pragma once

// Model weights on the GPU (docs/SPEC.md §4.6).
//
// All tensors live in one device allocation, in upload order, each at a 256-byte aligned
// offset; padding is zero. Each tensor keeps the layout of its weight file: transformers'
// [out_features, in_features], row-major, for BF16 linear weights. Kernels that need another
// layout repack at load time: a W4 layer keeps its packed integers, and joins its scales and zero
// points into `weight_groups` (nanoinfer/model/weight_specs.h). W3 and FP8 layers need no
// repacking.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/io/safetensors.h"
#include "nanoinfer/model/config.h"
#include "nanoinfer/model/weight_specs.h"

namespace nanoinfer::model {

// A tensor in device memory. Non-owning: valid while the DeviceWeights that holds it lives.
struct DeviceTensor {
  io::DType dtype = io::DType::kU8;
  std::vector<std::int64_t> shape;
  const std::byte* data = nullptr;  // Device pointer.
  std::size_t bytes = 0;

  std::int64_t numel() const;
};

class DeviceWeights {
 public:
  static constexpr std::size_t kAlignment = 256;

  // The host bytes of one tensor, valid until the next call.
  using Source = std::function<std::span<const std::byte>(const TensorSpec&)>;

  // Copies the tensors to one allocation on the current CUDA device, in the order given, asking
  // `source` for the bytes of each. Throws std::runtime_error if a name is repeated, `source`
  // gives another size than the shape and dtype, the device lacks memory, or a CUDA call fails.
  static DeviceWeights upload(std::span<const TensorSpec> specs, const Source& source);

  // Device memory upload() would allocate, padding included. Throws if a name is repeated.
  static std::size_t bytes_needed(std::span<const TensorSpec> specs);

  DeviceWeights() = default;
  ~DeviceWeights();
  DeviceWeights(DeviceWeights&& other) noexcept;
  DeviceWeights& operator=(DeviceWeights&& other) noexcept;
  DeviceWeights(const DeviceWeights&) = delete;
  DeviceWeights& operator=(const DeviceWeights&) = delete;

  const DeviceTensor& at(std::string_view name) const;  // Throws std::out_of_range if absent.
  std::size_t size() const { return tensors_.size(); }
  std::size_t allocated_bytes() const { return bytes_; }

 private:
  void release();

  std::byte* base_ = nullptr;
  std::size_t bytes_ = 0;
  std::map<std::string, DeviceTensor, std::less<>> tensors_;
};

// A decoder linear layer, in the model's weight format.
struct LinearWeights {
  WeightFormat format = WeightFormat::kBf16;
  DeviceTensor weight;  // BF16 or FP8 [out, in], or packed integers in 32-bit words.
  // [out, in / 128]: W4Group (W4) or a BF16 scale (W3). [out, 1]: a BF16 scale (FP8).
  std::optional<DeviceTensor> scales;
  std::optional<DeviceTensor> bias;  // BF16 [out]
};

struct LayerWeights {
  DeviceTensor input_norm;
  LinearWeights q_proj, k_proj, v_proj, o_proj;
  std::optional<DeviceTensor> q_norm, k_norm;  // BF16 [head_dim]; with ModelConfig::qk_norm.
  DeviceTensor post_attention_norm;
  LinearWeights gate_proj, up_proj, down_proj;
};

// The DeviceTensor fields point into `storage`: keep the whole struct together (moving the
// struct is fine; moving `storage` out of it leaves the fields dangling).
struct ModelWeights {
  ModelConfig config;
  DeviceWeights storage;
  DeviceTensor embed_tokens;
  std::vector<LayerWeights> layers;
  DeviceTensor final_norm;
  DeviceTensor lm_head;  // The same memory as embed_tokens when the embeddings are tied.
};

// Reads config.json, checks the weight files against the layout it implies in BF16 or, if the
// config says so, W4, W3, or FP8, and uploads them to the current CUDA device.
ModelWeights load_model(const std::filesystem::path& model_dir);

// Device memory load_model() would allocate, from the file headers alone; nothing is uploaded.
std::size_t model_weight_bytes(const std::filesystem::path& model_dir);

}  // namespace nanoinfer::model
