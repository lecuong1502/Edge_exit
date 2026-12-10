---
status: accepted
date: 2026-12-10
---

# Model matrix: three small models with BF16 KV, plus an out-of-family subset

The main matrix uses DeepSeek-R1-Distill-Qwen-1.5B, Qwen3-1.7B (thinking mode), and OpenReasoning-Nemotron-1.5B, all with BF16 KV cache, so precision varies only in the weights. An extension subset uses Llama-3.1-Nemotron-Nano-4B-v1.1 (Llama architecture, Llama 3.1 tokenizer) at W4-AWQ with FP8 KV cache, on MATH-500 and GPQA-Diamond only. Its results are compared only across methods within that model, never across models.

## Considered Options

- **Qwen3-4B-Thinking-2507 (the original plan).** Its BF16 KV cache at 32K tokens is about 4.8 GB, so it cannot run even one 32K sequence on a 6 GB GPU. Making it fit needs FP8 KV, which confounds the precision axis, or a 16K length cap, which biases overthinking measurements on hard benchmarks.
- **LFM2.5-1.2B-Thinking (the original plan).** Its hybrid convolution/attention architecture needs a new layer type in a from-scratch engine.
- **OpenReasoning-Nemotron-1.5B alone as the third model.** Cheap (Qwen2 architecture, identical shape to R1-Distill-Qwen-1.5B), but it shares a base model and tokenizer with the others, so on its own it does not answer "does this hold outside the Qwen family?".

## Consequences

- NanoInfer supports the Qwen2, Qwen3, and Llama (llama3 RoPE) architectures. FP8 KV is needed only for the extension subset.
- Qwen3-1.7B at BF16 does not fit on the 6 GB GPU at 32K context (about 4 GB of weights plus about 3.7 GB of KV). Its BF16 traces come from a trace GPU, and its practical measurement reference on the RTX 4050 is FP8.
- The extension subset is cut first if milestone N3 slips (see `docs/SPEC.md` §10). License terms for publishing traces must be checked for every model before release (NVIDIA Open Model License and Llama 3.1 Community License for Nemotron-Nano-4B; CC-BY-4.0 for OpenReasoning-Nemotron-1.5B).
