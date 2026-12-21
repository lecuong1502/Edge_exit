#include "nanoinfer/model/weight_specs.h"

#include <algorithm>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string_view>

#include "nanoinfer/kernels/int_layout.h"

namespace nanoinfer::model {

namespace {

// Element i of a tensor. Tensors of a mapped file may be unaligned, so it is copied out.
template <typename T>
T element(const io::TensorView& t, std::int64_t i) {
  T v;
  std::memcpy(&v, t.data.data() + static_cast<std::size_t>(i) * sizeof v, sizeof v);
  return v;
}

std::string shape_string(const std::vector<std::int64_t>& shape) {
  std::string s = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
  return s + "]";
}

bool same_tensor(const io::TensorView* a, const io::TensorView* b) {
  return a != nullptr && b != nullptr && a->dtype == b->dtype && a->shape == b->shape &&
         std::ranges::equal(a->data, b->data);
}

int bits_per_weight(WeightFormat format) {
  switch (format) {
    case WeightFormat::kBf16:
      return 16;
    case WeightFormat::kW4:
    case WeightFormat::kW4ZeroPoints:
      return 4;
    case WeightFormat::kW3:
      return 3;
    case WeightFormat::kFp8:
      return 8;
  }
  throw std::logic_error("unknown weight format");
}

// What a linear layer's input size must be a multiple of, for its GEMV.
int input_multiple(WeightFormat format) {
  switch (format) {
    case WeightFormat::kBf16:
      return 1;  // Not a matter of the layout: gemv() checks its own arguments.
    case WeightFormat::kW4:
    case WeightFormat::kW4ZeroPoints:
    case WeightFormat::kW3:
      return kernels::kIntGroupSize;
    case WeightFormat::kFp8:
      return kernels::kFp8InputMultiple;
  }
  throw std::logic_error("unknown weight format");
}

// The words of `count` packed integers, which start on a word.
std::int64_t packed_words(std::int64_t count, int bits) { return (count * bits + 31) / 32; }

// Adds the tensors of one linear layer's weight to `specs`.
using AddLinear = void (*)(std::vector<TensorSpec>& specs, WeightFormat format,
                           const std::string& layer, std::int64_t out, std::int64_t in);

void add_linear_on_device(std::vector<TensorSpec>& specs, WeightFormat format,
                          const std::string& layer, std::int64_t out, std::int64_t in) {
  const std::int64_t groups = in / kernels::kIntGroupSize;
  const TensorSpec packed = {
      layer + ".weight_packed", {out, packed_words(in, bits_per_weight(format))}, io::DType::kI32};
  switch (format) {
    case WeightFormat::kBf16:
      specs.push_back({layer + ".weight", {out, in}});
      return;
    case WeightFormat::kW4:
    case WeightFormat::kW4ZeroPoints:
      static_assert(sizeof(kernels::W4Group) == sizeof(std::uint32_t));
      specs.push_back(packed);
      specs.push_back({layer + std::string(kW4GroupsSuffix), {out, groups}, io::DType::kU32});
      return;
    case WeightFormat::kW3:
      specs.push_back(packed);
      specs.push_back({layer + ".weight_scale", {out, groups}});
      return;
    case WeightFormat::kFp8:
      specs.push_back({layer + ".weight", {out, in}, io::DType::kF8E4M3});
      specs.push_back({layer + ".weight_scale", {out, 1}});
      return;
  }
  throw std::logic_error("unknown weight format");
}

void add_linear_in_files(std::vector<TensorSpec>& specs, WeightFormat format,
                         const std::string& layer, std::int64_t out, std::int64_t in) {
  if (format == WeightFormat::kBf16 || format == WeightFormat::kFp8) {
    add_linear_on_device(specs, format, layer, out, in);  // The device layout is the files'.
    return;
  }
  const int bits = bits_per_weight(format);
  const std::int64_t groups = in / kernels::kIntGroupSize;
  specs.push_back({layer + ".weight_packed", {out, packed_words(in, bits)}, io::DType::kI32});
  specs.push_back({layer + ".weight_scale", {out, groups}});
  if (format == WeightFormat::kW4ZeroPoints) {  // Packed like the weights, but down each column.
    specs.push_back(
        {layer + ".weight_zero_point", {packed_words(out, bits), groups}, io::DType::kI32});
  }
  specs.push_back({layer + ".weight_shape", {2}, io::DType::kI64});
}

// Every tensor, with each linear layer's weight as `linear` lays it out.
std::vector<TensorSpec> tensor_specs(const ModelConfig& c, AddLinear add_linear) {
  const std::int64_t h = c.hidden_size;
  std::vector<TensorSpec> specs;
  auto linear = [&](const std::string& layer, std::int64_t out, std::int64_t in) {
    const int multiple = input_multiple(c.weight_format);
    if (in % multiple != 0) {
      throw WeightsError(layer + " has " + std::to_string(in) +
                         " inputs; its weight format needs a multiple of " +
                         std::to_string(multiple));
    }
    add_linear(specs, c.weight_format, layer, out, in);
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
    if (c.qk_norm) {
      specs.push_back({p + "self_attn.q_norm.weight", {c.head_dim}});
      specs.push_back({p + "self_attn.k_norm.weight", {c.head_dim}});
    }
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

std::vector<TensorSpec> file_tensor_specs(const ModelConfig& config) {
  return tensor_specs(config, add_linear_in_files);
}

std::vector<TensorSpec> device_tensor_specs(const ModelConfig& config) {
  return tensor_specs(config, add_linear_on_device);
}

void check_fp8_weight(const io::TensorView& weight, const std::string& name) {
  std::size_t nans = 0;  // Counted without an early exit, so that the loop vectorizes.
  for (const std::byte b : weight.data)
    nans += is_nan(kernels::Fp8{std::to_integer<std::uint8_t>(b)});
  if (nans != 0) throw WeightsError(name + " holds " + std::to_string(nans) + " NaNs");
}

std::vector<kernels::W4Group> w4_groups(const io::WeightSet& files, const std::string& layer) {
  const io::TensorView& scale = files.at(layer + ".weight_scale");
  const io::TensorView* zero = files.find(layer + ".weight_zero_point");
  const std::int64_t out = scale.shape.at(0), groups = scale.shape.at(1);
  std::vector<kernels::W4Group> result(static_cast<std::size_t>(out * groups));
  for (std::int64_t o = 0; o < out; ++o) {
    for (std::int64_t g = 0; g < groups; ++g) {
      kernels::W4Group& r = result[static_cast<std::size_t>(o * groups + g)];
      r.scale = element<kernels::Bf16>(scale, o * groups + g);
      r.zero = 0;
      if (zero != nullptr) {  // Output o is bits [4 * (o % 8), 4 * (o % 8) + 4) of word o / 8.
        const auto word = element<std::uint32_t>(*zero, o / kernels::kW4InputsPerWord * groups + g);
        const auto bits = (word >> (4 * (o % kernels::kW4InputsPerWord))) & 0xFu;
        r.zero = static_cast<std::int16_t>(static_cast<int>(bits) - 8);
      }
    }
  }
  return result;
}

void check_weight_files(const ModelConfig& config, const io::WeightSet& weights) {
  std::vector<std::string> problems;
  const std::vector<TensorSpec> specs = file_tensor_specs(config);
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
  constexpr std::string_view kPacked = ".weight_packed";
  for (const TensorSpec& spec : specs) {
    if (!spec.name.ends_with(kPacked)) continue;
    const std::string name =
        spec.name.substr(0, spec.name.size() - kPacked.size()) + ".weight_shape";
    const io::TensorView* t = weights.find(name);
    if (t == nullptr || t->dtype != io::DType::kI64 || t->shape != std::vector<std::int64_t>{2}) {
      continue;  // Reported above.
    }
    const std::vector<std::int64_t> want = {
        spec.shape[0], spec.shape[1] * 32 / bits_per_weight(config.weight_format)};
    const std::vector<std::int64_t> got = {element<std::int64_t>(*t, 0),
                                           element<std::int64_t>(*t, 1)};
    if (got != want) {
      problems.push_back(name + " holds " + shape_string(got) + ", but the layer is " +
                         shape_string(want));
    }
  }
  for (std::string_view name : weights.names()) {
    if (expected.count(name) == 0) {
      std::string p = "unexpected tensor " + std::string(name);
      if (name == "lm_head.weight" && config.tie_word_embeddings) {
        if (same_tensor(weights.find(name), weights.find("model.embed_tokens.weight"))) continue;
        p += " (config.json says tie_word_embeddings is true, but it is not the embeddings)";
      }
      problems.push_back(std::move(p));
    }
  }
  if (problems.empty()) return;

  constexpr std::size_t kShown = 20;
  std::string msg =
      "the weights do not match config.json (" + std::to_string(problems.size()) + " problems):";
  for (std::size_t i = 0; i < problems.size() && i < kShown; ++i) msg += "\n  " + problems[i];
  if (problems.size() > kShown) {
    msg += "\n  ... and " + std::to_string(problems.size() - kShown) + " more";
  }
  throw WeightsError(msg);
}

}  // namespace nanoinfer::model
