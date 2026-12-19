#include "nanoinfer/runtime/decode.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "nanoinfer/device_array.h"
#include "nanoinfer/kernels/softmax_entropy.h"

namespace nanoinfer::runtime {

std::string_view finish_reason_name(FinishReason reason) {
  return reason == FinishReason::kEos ? "eos" : "max_tokens";
}

Generation decode(model::Qwen2& model, KvCache& cache, KvCache::Sequence s,
                  std::span<const std::int32_t> prompt_ids, std::span<const std::int32_t> eos_ids,
                  std::int64_t max_new_tokens, const DecodeOptions& options) {
  const auto prompt = static_cast<std::int64_t>(prompt_ids.size());
  const int capacity = std::min(cache.capacity(s), model.max_length());
  if (prompt == 0 || max_new_tokens < 1 || max_new_tokens > capacity - prompt) {
    throw std::invalid_argument("decode: a prompt of " + std::to_string(prompt) + " tokens and " +
                                std::to_string(max_new_tokens) +
                                " new tokens do not fit a capacity of " + std::to_string(capacity));
  }

  int last_row = 0;  // The row of the last token within its forward() call.
  for (std::int64_t first = 0; first < prompt; first += kernels::kMaxRows) {
    const auto rows = std::min<std::int64_t>(kernels::kMaxRows, prompt - first);
    model.forward(cache, s, prompt_ids.subspan(first, rows), static_cast<int>(first));
    last_row = static_cast<int>(rows) - 1;
  }

  const int vocab = static_cast<int>(model.config().vocab_size);
  DeviceArray<kernels::SamplingParams> params(1);
  DeviceArray<kernels::SamplerKey> key(1);
  DeviceArray<double> lse_scratch(kernels::softmax_entropy_scratch_size(vocab, 1));
  DeviceArray<float> lse(1), entropy(1), scratch(kernels::sample_scratch_size(vocab, 1));
  DeviceArray<float> logprob(1);
  DeviceArray<std::int32_t> device_id(1);
  check_cuda(
      cudaMemcpy(params.get(), &options.sampling, sizeof options.sampling, cudaMemcpyHostToDevice),
      "copying the sampling settings");
  kernels::SamplerKey k{
      .seed = options.seed, .query_id = options.query_id, .branch_id = options.branch_id};

  Generation out;
  while (true) {
    const std::int64_t position = prompt + static_cast<std::int64_t>(out.output_ids.size());
    k.position = static_cast<std::uint32_t>(position);
    check_cuda(cudaMemcpy(key.get(), &k, sizeof k, cudaMemcpyHostToDevice), "copying the key");
    const float* logits = model.logits(last_row, 1);
    kernels::softmax_entropy(logits, vocab, 1, lse_scratch.get(), lse.get(), entropy.get(),
                             nullptr);
    kernels::sample(logits, vocab, 1, params.get(), key.get(), lse.get(), scratch.get(),
                    {.ids = device_id.get(), .logprobs = logprob.get()}, nullptr);
    std::int32_t id = -1;
    float lp = 0.0f;
    check_cuda(cudaMemcpy(&id, device_id.get(), sizeof id, cudaMemcpyDeviceToHost),
               "reading the next token");
    check_cuda(cudaMemcpy(&lp, logprob.get(), sizeof lp, cudaMemcpyDeviceToHost),
               "reading its logprob");
    if (id < 0) {
      throw std::runtime_error("the logits for position " + std::to_string(position) +
                               " contain a NaN or +inf, or no finite value");
    }
    out.output_ids.push_back(id);
    out.sampled_logprobs.push_back(lp);
    if (std::ranges::find(eos_ids, id) != eos_ids.end()) {
      out.finish_reason = FinishReason::kEos;
      return out;
    }
    if (static_cast<std::int64_t>(out.output_ids.size()) == max_new_tokens) return out;
    model.forward(cache, s, std::span(&id, 1), static_cast<int>(position));
    last_row = 0;
  }
}

}  // namespace nanoinfer::runtime
