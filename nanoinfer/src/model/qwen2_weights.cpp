#include "nanoinfer/model/qwen2_weights.h"

#include <set>
#include <string_view>

namespace nanoinfer::model {

namespace {

std::string shape_string(const std::vector<std::int64_t>& shape) {
  std::string s = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
  return s + "]";
}

}  // namespace

std::vector<TensorSpec> qwen2_tensor_specs(const ModelConfig& c) {
  const std::int64_t h = c.hidden_size;
  std::vector<TensorSpec> specs;
  specs.push_back({"model.embed_tokens.weight", {c.vocab_size, h}});
  for (std::int64_t i = 0; i < c.num_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    specs.push_back({p + "input_layernorm.weight", {h}});
    specs.push_back({p + "self_attn.q_proj.weight", {c.q_dim(), h}});
    if (c.attention_bias) specs.push_back({p + "self_attn.q_proj.bias", {c.q_dim()}});
    specs.push_back({p + "self_attn.k_proj.weight", {c.kv_dim(), h}});
    if (c.attention_bias) specs.push_back({p + "self_attn.k_proj.bias", {c.kv_dim()}});
    specs.push_back({p + "self_attn.v_proj.weight", {c.kv_dim(), h}});
    if (c.attention_bias) specs.push_back({p + "self_attn.v_proj.bias", {c.kv_dim()}});
    specs.push_back({p + "self_attn.o_proj.weight", {h, c.q_dim()}});
    specs.push_back({p + "post_attention_layernorm.weight", {h}});
    specs.push_back({p + "mlp.gate_proj.weight", {c.intermediate_size, h}});
    specs.push_back({p + "mlp.up_proj.weight", {c.intermediate_size, h}});
    specs.push_back({p + "mlp.down_proj.weight", {h, c.intermediate_size}});
  }
  specs.push_back({"model.norm.weight", {h}});
  if (!c.tie_word_embeddings) specs.push_back({"lm_head.weight", {c.vocab_size, h}});
  return specs;
}

void check_qwen2_weights(const ModelConfig& config, const io::WeightSet& weights, io::DType dtype) {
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
    if (t->dtype != dtype) {
      problems.push_back(spec.name + " has dtype " + std::string(io::dtype_name(t->dtype)) +
                         ", expected " + std::string(io::dtype_name(dtype)));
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
