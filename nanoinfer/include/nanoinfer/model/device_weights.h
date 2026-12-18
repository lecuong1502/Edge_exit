#pragma once

// Model weights on the GPU (docs/SPEC.md §4.6).
//
// All tensors live in one device allocation, in upload order, each at a 256-byte aligned
// offset; padding is zero. Each tensor keeps the layout of its weight file: transformers'
// [out_features, in_features], row-major, for linear weights. Kernels that need another layout
// repack at load time, and record it here.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/io/safetensors.h"
#include "nanoinfer/model/config.h"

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

  // Copies the named tensors to one allocation on the current CUDA device, in the order given.
  // Throws std::runtime_error if a name is missing or repeated, the device lacks memory, or a
  // CUDA call fails.
  static DeviceWeights upload(const io::WeightSet& weights, std::span<const std::string> names);

  // Device memory upload() would allocate, padding included. Throws as upload() on the names.
  static std::size_t bytes_needed(const io::WeightSet& weights, std::span<const std::string> names);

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

struct Qwen2LayerWeights {
  DeviceTensor input_norm;
  DeviceTensor q_proj, q_bias;
  DeviceTensor k_proj, k_bias;
  DeviceTensor v_proj, v_bias;
  DeviceTensor o_proj;
  DeviceTensor post_attention_norm;
  DeviceTensor gate_proj, up_proj, down_proj;
};

// The DeviceTensor fields point into `storage`: keep the whole struct together (moving the
// struct is fine; moving `storage` out of it leaves the fields dangling).
struct Qwen2Weights {
  ModelConfig config;
  DeviceWeights storage;
  DeviceTensor embed_tokens;
  std::vector<Qwen2LayerWeights> layers;
  DeviceTensor final_norm;
  DeviceTensor lm_head;  // The same memory as embed_tokens when the embeddings are tied.
};

// Reads config.json, checks the weight files against the Qwen2 layout (BF16 for now), and
// uploads them to the current CUDA device.
Qwen2Weights load_qwen2(const std::filesystem::path& model_dir);

// Device memory load_qwen2() would allocate, from the file headers alone; nothing is uploaded.
std::size_t qwen2_weight_bytes(const std::filesystem::path& model_dir);

}  // namespace nanoinfer::model
