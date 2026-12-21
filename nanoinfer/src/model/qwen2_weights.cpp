#include "nanoinfer/model/qwen2_weights.h"

#include <cstring>
#include <set>
#include <string_view>

namespace nanoinfer::model {

namespace {

std::string shape_string(const std::vector<std::int64_t>& shape) {
  std::string s = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
  return s + "]";
}

// Adds the tensors of one linear layer's weight to `specs`.
using AddLinear = void (*)(std::vector<TensorSpec>& specs, const ModelConfig& c,
                           const std::string& layer, std::int64_t out, std::int64_t in);

void add_linear_in_files(std::vector<TensorSpec>& specs, const ModelConfig& c,
                         const std::string& layer, std::int64_t out, std::int64_t in) {
  if (!c.w4) {
    specs.push_back({layer + ".weight", {out, in}});
    return;
  }
  const std::int64_t groups = in / kernels::kW4GroupSize;
  specs.push_back(
      {layer + ".weight_packed", {out, in / kernels::kW4InputsPerWord}, io::DType::kI32});
  specs.push_back({layer + ".weight_scale", {out, groups}});
  if (c.w4->zero_points) {  // Packed like the weights, but down each column.
    const std::int64_t words = (out + kernels::kW4InputsPerWord - 1) / kernels::kW4InputsPerWord;
    specs.push_back({layer + ".weight_zero_point", {words, groups}, io::DType::kI32});
  }
  specs.push_back({layer + ".weight_shape", {2}, io::DType::kI64});
}

void add_linear_on_device(std::vector<TensorSpec>& specs, const ModelConfig& c,
                          const std::string& layer, std::int64_t out, std::int64_t in) {
  if (!c.w4) {
    specs.push_back({layer + ".weight", {out, in}});
    return;
  }
  specs.push_back(
      {layer + ".weight_packed", {out, in / kernels::kW4InputsPerWord}, io::DType::kI32});
  static_assert(sizeof(kernels::W4Group) == sizeof(std::uint32_t));
  specs.push_back(
      {layer + std::string(kW4GroupsSuffix), {out, in / kernels::kW4GroupSize}, io::DType::kU32});
}

// Every tensor, with each linear layer's weight as `linear` lays it out.
std::vector<TensorSpec> tensor_specs(const ModelConfig& c, AddLinear add_linear) {
  const std::int64_t h = c.hidden_size;
  std::vector<TensorSpec> specs;
  auto linear = [&](const std::string& layer, std::int64_t out, std::int64_t in) {
    if (c.w4 && in % kernels::kW4GroupSize != 0) {
      throw WeightsError(layer + " has " + std::to_string(in) +
                         " inputs; a W4 layer needs a multiple of 128");
    }
    add_linear(specs, c, layer, out, in);
  };
  specs.push_back({"model.embed_tokens.weight", {c.vocab_size, h}});
  for (std::int64_t i = 0; i < c.num_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    specs.push_back({p + "input_layernorm.weight", {h}});
    linear(p + "self_attn.q_proj", c.q_dim(), h);
    if (c.attention_bias) specs.push_back({p + "self_attn.q_proj.bias", {c.q_dim()}});
    linear(p + "self_attn.k_proj", c.kv_dim(), h);
    if (c.attention_bias) specs.push_back({p + "self_attn.k_proj.bias", {c.kv_dim()}});
    linear(p + "self_attn.v_proj", c.kv_dim(), h);
    if (c.attention_bias) specs.push_back({p + "self_attn.v_proj.bias", {c.kv_dim()}});
    linear(p + "self_attn.o_proj", h, c.q_dim());
    specs.push_back({p + "post_attention_layernorm.weight", {h}});
    linear(p + "mlp.gate_proj", c.intermediate_size, h);
    linear(p + "mlp.up_proj", c.intermediate_size, h);
    linear(p + "mlp.down_proj", h, c.intermediate_size);
  }
  specs.push_back({"model.norm.weight", {h}});
  if (!c.tie_word_embeddings) specs.push_back({"lm_head.weight", {c.vocab_size, h}});
  return specs;
}

}  // namespace

std::vector<TensorSpec> qwen2_tensor_specs(const ModelConfig& config) {
  return tensor_specs(config, add_linear_in_files);
}

std::vector<TensorSpec> qwen2_device_specs(const ModelConfig& config) {
  return tensor_specs(config, add_linear_on_device);
}

std::vector<kernels::W4Group> w4_groups(const io::WeightSet& files, const std::string& layer) {
  // Tensors of a mapped file may be unaligned, so every element is copied out.
  auto element = [](const io::TensorView& t, std::int64_t i, auto v) {
    std::memcpy(&v, t.data.data() + static_cast<std::size_t>(i) * sizeof v, sizeof v);
    return v;
  };
  const io::TensorView& packed = files.at(layer + ".weight_packed");
  const io::TensorView& shape = files.at(layer + ".weight_shape");
  const io::TensorView& scale = files.at(layer + ".weight_scale");
  const io::TensorView* zero = files.find(layer + ".weight_zero_point");
  const std::int64_t out = scale.shape.at(0), groups = scale.shape.at(1);
  const std::int64_t in = packed.shape.at(1) * kernels::kW4InputsPerWord;
  if (element(shape, 0, std::int64_t{}) != out || element(shape, 1, std::int64_t{}) != in) {
    throw WeightsError(layer + ".weight_shape is not " + shape_string({out, in}) +
                       ", the shape of its packed weights");
  }
  std::vector<kernels::W4Group> result(static_cast<std::size_t>(out * groups));
  for (std::int64_t o = 0; o < out; ++o) {
    for (std::int64_t g = 0; g < groups; ++g) {
      kernels::W4Group& r = result[static_cast<std::size_t>(o * groups + g)];
      r.scale = element(scale, o * groups + g, kernels::Bf16{});
      r.zero = 0;
      if (zero != nullptr) {  // Output o is bits [4 * (o % 8), 4 * (o % 8) + 4) of word o / 8.
        const auto word =
            element(*zero, o / kernels::kW4InputsPerWord * groups + g, std::uint32_t{});
        const auto bits = (word >> (4 * (o % kernels::kW4InputsPerWord))) & 0xFu;
        r.zero = static_cast<std::int16_t>(static_cast<int>(bits) - 8);
      }
    }
  }
  return result;
}

void check_qwen2_weights(const ModelConfig& config, const io::WeightSet& weights) {
  std::vector<std::string> problems;
  const std::vector<TensorSpec> specs = qwen2_tensor_specs(config);
  std::set<std::string_view> expected;  // Views into `specs`.
  for (const TensorSpec& spec : specs) {
    expected.insert(spec.name);
    const io::TensorView* t = weights.find(spec.name);
    if (t == nullptr) {
      problems.push_back("missing " + spec.name);
      continue;
    }
    if (t->shape != spec.shape) {
      problems.push_back(spec.name + " has shape " + shape_string(t->shape) + ", expected " +
                         shape_string(spec.shape));
    }
    if (t->dtype != spec.dtype) {
      problems.push_back(spec.name + " has dtype " + std::string(io::dtype_name(t->dtype)) +
                         ", expected " + std::string(io::dtype_name(spec.dtype)));
    }
  }
  for (std::string_view name : weights.names()) {
    if (expected.count(name) == 0) {
      std::string p = "unexpected tensor " + std::string(name);
      if (name == "lm_head.weight" && config.tie_word_embeddings)
        p += " (config.json says tie_word_embeddings is true)";
      problems.push_back(std::move(p));
    }
  }
  if (problems.empty()) return;

  constexpr std::size_t kShown = 20;
  std::string msg = "the weights do not match the Qwen2 config (" +
                    std::to_string(problems.size()) + " problems):";
  for (std::size_t i = 0; i < problems.size() && i < kShown; ++i) msg += "\n  " + problems[i];
  if (problems.size() > kShown) {
    msg += "\n  ... and " + std::to_string(problems.size() - kShown) + " more";
  }
  throw WeightsError(msg);
}

}  // namespace nanoinfer::model
