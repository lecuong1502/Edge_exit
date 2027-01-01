#include "nanoinfer/runtime/decode.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

#include "nanoinfer/device_array.h"
#include "nanoinfer/kernels/logit_hash.h"
#include "nanoinfer/kernels/softmax_entropy.h"

namespace nanoinfer::runtime {

std::string_view finish_reason_name(FinishReason reason) {
  switch (reason) {
    case FinishReason::kEos:
      return "eos";
    case FinishReason::kMaxTokens:
      return "max_tokens";
    case FinishReason::kStopped:
      return "stopped";
  }
  throw std::logic_error("unknown finish reason");
}

kernels::SamplingParams sampling_params(const io::Sampling& s) {
  return {.temperature = static_cast<float>(s.temperature),
          .top_p = static_cast<float>(s.top_p),
          .top_k = static_cast<std::int32_t>(s.top_k)};
}

namespace {

void require(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument("decode: " + what);
}

// Device buffers to choose one token for each of up to kMaxRows rows of logits.
class Chooser {
 public:
  Chooser(int vocab, bool hashes)
      : vocab_(vocab),
        params_(kernels::kMaxRows),
        keys_(kernels::kMaxRows),
        lse_scratch_(kernels::softmax_entropy_scratch_size(vocab, kernels::kMaxRows)),
        lse_(kernels::kMaxRows),
        entropy_(kernels::kMaxRows),
        sample_scratch_(kernels::sample_scratch_size(vocab, kernels::kMaxRows)),
        logprobs_(kernels::kMaxRows),
        ids_(kernels::kMaxRows),
        hashes_(hashes ? kernels::kMaxRows : 0) {}

  struct Choice {
    std::int32_t id;
    float logprob;
    std::uint64_t hash;
  };

  // Row r of `logits` uses params[r] and keys[r]. Throws std::runtime_error naming `positions`
  // if a row has a NaN or +inf, or no finite logit.
  std::span<const Choice> choose(const float* logits,
                                 std::span<const kernels::SamplingParams> params,
                                 std::span<const kernels::SamplerKey> keys) {
    const int rows = static_cast<int>(params.size());
    check_cuda(
        cudaMemcpy(params_.get(), params.data(), params.size_bytes(), cudaMemcpyHostToDevice),
        "copying the sampling settings");
    check_cuda(cudaMemcpy(keys_.get(), keys.data(), keys.size_bytes(), cudaMemcpyHostToDevice),
               "copying the sampler keys");
    kernels::softmax_entropy(logits, vocab_, rows, lse_scratch_.get(), lse_.get(), entropy_.get(),
                             nullptr);
    kernels::sample(logits, vocab_, rows, params_.get(), keys_.get(), lse_.get(),
                    sample_scratch_.get(), {.ids = ids_.get(), .logprobs = logprobs_.get()},
                    nullptr);
    std::array<std::int32_t, kernels::kMaxRows> ids{};
    std::array<float, kernels::kMaxRows> logprobs{};
    std::array<std::uint64_t, kernels::kMaxRows> hashes{};
    if (hashes_.size() > 0) {
      kernels::logit_hash(logits, vocab_, rows, hashes_.get(), nullptr);
      check_cuda(cudaMemcpy(hashes.data(), hashes_.get(), rows * sizeof(std::uint64_t),
                            cudaMemcpyDeviceToHost),
                 "reading the logit hashes");
    }
    check_cuda(
        cudaMemcpy(ids.data(), ids_.get(), rows * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
        "reading the next tokens");
    check_cuda(
        cudaMemcpy(logprobs.data(), logprobs_.get(), rows * sizeof(float), cudaMemcpyDeviceToHost),
        "reading their logprobs");
    for (int r = 0; r < rows; ++r) {
      if (ids[r] < 0) {
        throw std::runtime_error("the logits of query " + std::to_string(keys[r].query_id) +
                                 " for position " + std::to_string(keys[r].position) +
                                 " contain a NaN or +inf, or no finite value");
      }
      choices_[r] = {ids[r], logprobs[r], hashes[r]};
    }
    return std::span(choices_).first(rows);
  }

 private:
  int vocab_;
  DeviceArray<kernels::SamplingParams> params_;
  DeviceArray<kernels::SamplerKey> keys_;
  DeviceArray<double> lse_scratch_;
  DeviceArray<float> lse_, entropy_, sample_scratch_, logprobs_;
  DeviceArray<std::int32_t> ids_;
  DeviceArray<std::uint64_t> hashes_;
  std::array<Choice, kernels::kMaxRows> choices_{};
};

}  // namespace

std::vector<Generation> decode_batch(model::CausalLm& model, KvCache& cache,
                                     std::span<const Slot> slots,
                                     std::span<const std::int32_t> eos_ids,
                                     std::int64_t max_new_tokens, bool logit_hashes,
                                     measure::PhaseTimer* timer) {
  require(!slots.empty() && slots.size() <= kernels::kMaxRows,
          "a static batch has 1 to " + std::to_string(kernels::kMaxRows) + " slots, not " +
              std::to_string(slots.size()));
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const Slot& slot = slots[i];
    for (std::size_t j = 0; j < i; ++j) {
      require(slots[j].sequence.index != slot.sequence.index,
              "slots " + std::to_string(j) + " and " + std::to_string(i) + " share a sequence");
    }
    const auto prompt = static_cast<std::int64_t>(slot.prompt_ids.size());
    const int capacity = std::min(cache.capacity(slot.sequence), model.max_length());
    require(slot.first_position >= 0 && prompt > 0 && max_new_tokens >= 1 &&
                max_new_tokens <= capacity - slot.first_position - prompt,
            "a prompt of " + std::to_string(prompt) + " tokens at position " +
                std::to_string(slot.first_position) + " and " + std::to_string(max_new_tokens) +
                " new tokens do not fit a capacity of " + std::to_string(capacity));
    try {  // The first prefill call's write, so that no slot runs if one cannot.
      (void)cache.check_write(slot.sequence, slot.first_position,
                              static_cast<int>(std::min<std::int64_t>(prompt, kernels::kMaxRows)));
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument("decode: slot " + std::to_string(i) + ": " + e.what());
    }
  }

  const int n = static_cast<int>(slots.size());
  Chooser chooser(static_cast<int>(model.config().vocab_size), logit_hashes);
  std::vector<Generation> out(n);
  std::vector<bool> done(n, false);
  // Where slot i's next token goes: its position, which also keys its draw.
  auto next_position = [&](int i) {
    return slots[i].first_position +
           static_cast<int>(slots[i].prompt_ids.size() + out[i].output_ids.size());
  };
  auto key = [&](int i) {
    const DecodeOptions& o = slots[i].options;
    return kernels::SamplerKey{.seed = o.seed,
                               .query_id = o.query_id,
                               .position = static_cast<std::uint32_t>(next_position(i)),
                               .branch_id = o.branch_id};
  };
  // Appends the choices for `rows` (slot indices, in row order).
  auto choose = [&](const float* logits, std::span<const int> rows) {
    std::array<kernels::SamplingParams, kernels::kMaxRows> params{};
    std::array<kernels::SamplerKey, kernels::kMaxRows> keys{};
    for (std::size_t r = 0; r < rows.size(); ++r) {
      params[r] = slots[rows[r]].options.sampling;
      keys[r] = key(rows[r]);
    }
    const auto choices = chooser.choose(logits, std::span(params).first(rows.size()),
                                        std::span(keys).first(rows.size()));
    for (std::size_t r = 0; r < rows.size(); ++r) {
      Generation& g = out[rows[r]];
      g.output_ids.push_back(choices[r].id);
      g.sampled_logprobs.push_back(choices[r].logprob);
      if (logit_hashes) g.logit_hashes.push_back(choices[r].hash);
      if (std::ranges::find(eos_ids, choices[r].id) != eos_ids.end()) {
        g.finish_reason = FinishReason::kEos;
        done[rows[r]] = true;
      } else if (slots[rows[r]].stop && slots[rows[r]].stop(g.output_ids)) {
        g.finish_reason = FinishReason::kStopped;
        done[rows[r]] = true;
      } else if (static_cast<std::int64_t>(g.output_ids.size()) == max_new_tokens) {
        done[rows[r]] = true;
      }
    }
  };

  // Prefill, one slot after another, in calls of up to kMaxRows prompt tokens; a slot's first
  // token comes from its last prompt token's logits. The timer starts here, after the buffers
  // above are allocated.
  if (timer != nullptr) timer->start();
  for (int i = 0; i < n; ++i) {
    const auto prompt = static_cast<std::int64_t>(slots[i].prompt_ids.size());
    int last_row = 0;
    for (std::int64_t first = 0; first < prompt; first += kernels::kMaxRows) {
      const auto rows = std::min<std::int64_t>(kernels::kMaxRows, prompt - first);
      model.forward(cache, slots[i].sequence, slots[i].prompt_ids.subspan(first, rows),
                    slots[i].first_position + static_cast<int>(first));
      last_row = static_cast<int>(rows) - 1;
    }
    const int row[] = {i};
    choose(model.logits(last_row, 1), row);
  }
  if (timer != nullptr) timer->end(measure::Phase::kPrefill);

  // Decode: each step runs the last token of every slot still going.
  while (true) {
    std::array<int, kernels::kMaxRows> rows{};
    std::array<model::CausalLm::Token, kernels::kMaxRows> tokens{};
    int count = 0;
    for (int i = 0; i < n; ++i) {
      if (done[i]) continue;
      rows[count] = i;
      tokens[count] = {.sequence = slots[i].sequence,
                       .id = out[i].output_ids.back(),
                       .position = next_position(i) - 1};
      ++count;
    }
    if (count == 0) {
      if (timer != nullptr) timer->end(measure::Phase::kDecode);
      return out;
    }
    model.forward(cache, std::span(tokens).first(count));
    choose(model.logits(0, count), std::span(rows).first(count));
  }
}

Generation decode(model::CausalLm& model, KvCache& cache, KvCache::Sequence s,
                  std::span<const std::int32_t> prompt_ids, std::span<const std::int32_t> eos_ids,
                  std::int64_t max_new_tokens, const DecodeOptions& options) {
  const Slot slot{.sequence = s, .prompt_ids = prompt_ids, .options = options};
  return decode_batch(model, cache, std::span(&slot, 1), eos_ids, max_new_tokens)[0];
}

}  // namespace nanoinfer::runtime
