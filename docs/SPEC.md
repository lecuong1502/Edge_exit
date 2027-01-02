# EdgeExit System Specification

Version 0.1 (2026-12-10). Status: **accepted design; build scaffold (#2), loader (#6), BF16 kernels (#7), and Qwen2 graph with greedy decoding (#8) implemented; later issues are named where they apply.**

This document specifies what we build to answer the research questions in [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md). Architectural decisions and their reasons are in [`adr/`](adr/), and terms are defined in [`../CONTEXT.md`](../CONTEXT.md). When this spec and the research plan disagree, the ADRs win, then this spec, then the plan.

---

## 1. Scope

**In scope**
- NanoInfer: a from-scratch C++/CUDA inference engine for small decoder-only reasoning models on sm_89 GPUs. It covers trace generation, the signal pass, exit-answer generation, and online runs with latency and energy measurement.
- `exitrules`, a C++ library of stopping rules, and the `edgeexit-replay` CLI.
- A Python offline tier: building quantized models, golden files, run specs, probe training, fidelity checks, grading, analysis.
- The Bounded-Entropy Probe (BEP) as a signal extractor, in PyTorch first (for prototyping, offline) and then as a fused CUDA kernel in NanoInfer.

**Out of scope**
- Python on any measured path (ADR-0002).
- GPUs other than sm_89 (ADR-0003).
- A tokenizer inside the engine (ADR-0006).
- Paged attention, continuous batching, multi-GPU, and serving APIs.
- Speculative-decoding methods (SpecExit). They are discussed in the paper, not run.

---

## 2. Architecture

```
               Python tier (offline, edgeexit/)                    C++/CUDA tier (nanoinfer/)
 ┌──────────────────────────────────────────────┐   files   ┌─────────────────────────────────────┐
 │ quant/    build BF16/FP8/W4/W3 checkpoints   │ ────────► │ load safetensors                    │
 │ runspec/  chat template + tokenize → IDs     │ ────────► │ nanoinfer generate   → traces       │
 │ oracle/   HF golden files                    │ ────────► │ nanoinfer signals    → signals      │
 │ probes/   train hidden-state probes → weights│ ────────► │ nanoinfer answers    → exit answers │
 │ fidelity/ run original method code           │           │ nanoinfer run        → measurements │
 │ eval/     detokenize + grade                 │ ◄──────── │ edgeexit-replay (no CUDA)           │
 │ analysis/ stats, Pareto, figures             │ ◄──────── │   → exit decisions (JSONL)          │
 └──────────────────────────────────────────────┘           └─────────────────────────────────────┘
```

**End-to-end flow for one (model, precision, benchmark, seed):**
1. `edgeexit.runspec` writes a run spec, all in token IDs.
2. `nanoinfer generate` produces full traces (static batch, deterministic).
3. `nanoinfer signals` computes every registered signal at its checkpoints over the stored traces.
4. `edgeexit-replay` applies each stopping rule × threshold grid to the signals and emits exit positions.
5. `nanoinfer answers` generates exit answers only at the distinct (query, exit position, exit suffix) triples requested in step 4, plus the label checkpoints (§6.6). Results are cached by key.
6. `edgeexit.eval` detokenizes and grades, and `edgeexit.analysis` aggregates.
7. For selected combinations, `nanoinfer run` performs online runs at batch 1 on the measurement GPU, and the results are checked against replay (§9, T5).

---

## 3. Repository layout

```
.
├── AGENTS.md  CLAUDE.md  CONTEXT.md  README.md
├── CMakeLists.txt                  # top-level C++/CUDA build (sm_89 only)
├── pyproject.toml  uv.lock         # Python tier, project-local .venv/
├── nanoinfer/                      # Tier 1: C++/CUDA
│   ├── include/nanoinfer/          # public headers
│   ├── src/
│   │   ├── io/                     # safetensors (mmap), run spec reader, trace/signal writers
│   │   ├── model/                  # config, weight layout, and the decoder graph (Qwen2, Qwen3; Llama later)
│   │   ├── kernels/                # rmsnorm, rope, attention, gemv (bf16, w4, w3, fp8), fp8 input, online softmax/entropy, bep
│   │   ├── runtime/                # static KV cache, CUDA graphs, static batch, Philox sampler
│   │   ├── signals/                # signal extractors
│   │   ├── replay/                 # signals reader, sweeps, and replay of stopping rules (no CUDA)
│   │   ├── steering/               # logits processors (NoWait, logit penalty)
│   │   └── measure/                # CUDA events, NVML energy counter, thermal/clock log
│   ├── exitrules/                  # stopping rules (pure C++, no CUDA): include/, src/, tests/
│   ├── testing/                    # test support (pure C++, no CUDA): golden-file reader
│   ├── tools/                      # CLI entry points: nanoinfer, edgeexit-replay
│   └── tests/                      # GoogleTest
├── edgeexit/                       # Tier 2: Python package
│   ├── runspec/  quant/  oracle/  probes/  fidelity/  eval/  analysis/
├── tests/                          # pytest for the Python tier
├── configs/                        # YAML: models/ (one per model), benchmarks.yaml, runspec.yaml, quant.yaml, baselines.yaml; sweeps/ (JSON rules files, §6.5)
├── third_party/                    # third-party inventory (README.md) and licenses; pinned versions
├── data/                           # git-ignored: checkpoints, traces, signals, results
└── docs/  SPEC.md  RESEARCH_PLAN.md  adr/  gates/  research/   # research/: paper notes, citation audit
```

---

## 4. NanoInfer engine

### 4.1 Models

| Model | Architecture | Role | Notes |
|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | Qwen2 (QKV bias, untied embeddings, 28L, 2 KV heads) | Main | First model through N1 |
| Qwen3-1.7B (thinking mode) | Qwen3 (QK-norm, tied embeddings, 28L, 8 KV heads) | Main | BF16 does not fit at 32K on 6 GB; BF16 traces come from a trace GPU |
| OpenReasoning-Nemotron-1.5B | Qwen2 (same shape as R1-Distill-1.5B) | Main | No extra engine work |
| Llama-3.1-Nemotron-Nano-4B-v1.1 | Llama (llama3 RoPE, untied embeddings, 32L, 8 KV heads, 128K vocab) | Extension subset | W4-AWQ + FP8 KV only; reasoning toggled by system prompt `detailed thinking on` |

Shapes above come from the models' `config.json`. The engine reads them from the config at load time and never hard-codes them.

### 4.2 Precisions

| Code | Weights | KV cache | Kernel source |
|---|---|---|---|
| BF16 | BF16 | BF16 | own |
| FP8 | FP8 E4M3 (W8A8) | BF16 | own FP8 GEMV (#18, ADR-0013) |
| W4-AWQ, W4-GPTQ | INT4, group 128 | BF16 | own W4 GEMV (#16, ADR-0011; Marlin was audited and not vendored) |
| W3 | INT3 GPTQ, group 128, uniform | BF16 | own W3 GEMV (#17, ADR-0012; exllamav2 was audited and not vendored) |
| W4-AWQ + KV8 | INT4 | FP8 | extension subset only |

The LM head stays BF16, as the builder's example recipes leave it (below). Its dtype, read from the written weights, is recorded in the manifest, because Part G depends on it (`RESEARCH_PLAN.md` §6.3).

**Quantized models** (#15). `python -m edgeexit.quant build` makes them with llm-compressor (pinned in `uv.lock`, group `quant`) from each main-matrix model's BF16 snapshot. It writes compressed-tensors models to `data/quantized/<model>/<precision>/`, each with the source's tokenizer and a manifest of kind `quantized_model` (§6.1). `configs/quant.yaml` holds the settings:
- `w4-awq`: AWQ with the tool's default settings, then INT4 weights in groups of 128, asymmetric (a zero point per group). AWQ keeps its cached activations on the CPU, which changes no result: one layer's `down_proj` inputs alone would fill the GPU.
- `w4-gptq`: GPTQ, INT4, group 128, symmetric.
- `w3`: GPTQ, INT3, group 128, symmetric: the W3G128 of the quantization literature [3][4].
- `fp8`: llm-compressor's `FP8_DYNAMIC`. Weights are FP8 E4M3 with a scale per output channel, and each Linear layer's input is quantized to FP8 per token at run time, as compressed-tensors defines it (§6.8). It needs no calibration.
- Every Linear layer of the decoder is quantized. The LM head and the embeddings stay BF16, as every example recipe of llm-compressor leaves them. The library's own default would quantize the LM head too. The manifest's `lm_head_dtype` is read from the written weights, not from the settings.
- AWQ and GPTQ calibrate on 128 windows of generic web text: C4's first English training shard, pinned to a commit. GPTQ's windows are 2048 tokens, as in the GPTQ paper; AWQ's are 512, AutoAWQ's default, since AWQ caches every calibration token's layer inputs and 2048 tokens ran a 23 GB machine out of memory. Each window is drawn from a random document longer than the window, at a random place, with seed 0, as the GPTQ paper draws it. The manifest records the source, the settings, and a digest of the token windows.

**Perplexity check.** `python -m edgeexit.quant perplexity` scores each model's BF16 snapshot and its quantized models with Transformers on the GPU, over non-overlapping windows of 2048 tokens. Transformers decompresses a quantized model's weights to BF16 and, for `fp8`, quantizes each Linear layer's input by the rule of §6.8. There are two sources:
- the whole WikiText-2 test split, as quantization papers report it;
- reasoning text: 128 windows from OpenR1-Math-220k. Each problem, in file order, is followed by its first complete DeepSeek-R1 generation that math-verify marked correct. A problem whose text, whitespace aside, appears in a benchmark query's prompt is skipped. Reworded copies are not detected; for a perplexity check that is acceptable.
- Results go to `data/perplexity/<run-id>/results.json`, with the command, the commit, the library versions, the device, each quantized model's manifest hash, and a digest of each source's token windows. The command also prints the table as Markdown.

### 4.3 Runtime

- Batch-1 decode with CUDA graphs captured per context-length bucket, and a static batch mode (B ≤ 16) for trace generation.
- CUDA graphs (`nanoinfer/runtime/cuda_graph.h`, used by `nanoinfer/model/causal_lm.h`, #12): a decode step, a `CausalLm::forward()` whose tokens are each of a different sequence, launches one captured graph per (row count, length bucket). So batch-1 and static-batch decode steps run as graphs, and so do side-branch tokens. Prefill, with up to 16 tokens of one sequence per call, launches each kernel: its launch cost is shared by 16 rows, and its row counts would add up to 15 graphs per bucket.
  - The length bucket is the smallest power of two that is at least the largest position + 1 and at least 256, capped at the length the model was made for. A length of 32,768 has 8 buckets for each of the 16 row counts.
  - Each graph takes device memory, which the memory check before the weight upload does not count. So `nanoinfer generate` captures every graph it can need, for 1 to `--batch` rows and every bucket, right after the upload, uploads each to the device, and logs how much memory they took. A run short of memory then fails before its first query. A decode step whose graph is missing captures it.
  - A graph holds device pointers: the weights, the buffers, and the KV cache. Token IDs, positions, and where each row's sequence is are copied to the device before each launch, so one graph serves any tokens. A forward pass on another `KvCache` drops the graphs and captures new ones.
  - Attention's grid covers the bucket, and blocks past a row's position do nothing (§4.7), so a graph gives the bits of launching each kernel directly. `CausalLm::Launch::kDirect` and `nanoinfer generate --no-cuda-graphs` launch each kernel; tests compare the two bit for bit.
  - Outside the graphs, launched directly at every step: the LM head, `softmax_entropy`, `sample`, and `logit_hash`, and the copies of inputs and results. The probes of the signal pass (#24) use only these. The kernels of hidden-state probes (#29), which do not exist yet, must also run outside the forward graphs, so that phase timing (§6.7) can give their time to the probe and answer phases.
- Static batch (`nanoinfer/runtime/decode.h`, #11): a fixed set of up to 16 sequences, main sequences or side branches, each with its own prompt, sampling settings, and sampler key, runs until its last sequence finishes.
  - Each prompt is prefilled on its own, in calls of up to 16 positions.
  - Each decode step then runs one token of every sequence still going, each at its own position, as the rows of one forward pass. A sequence that finishes leaves the rows, and the batch does not refill its slot (no continuous batching).
  - Batch 1 is the same code with one slot, so a sequence gets the same logits, tokens, and logprobs whatever its batch (T3).
- A static, preallocated KV cache sized from the run spec's maximum length (32K tokens by default).
- Sampling uses temperature, top-p, and top-k (0 = off; Qwen3's card sets 20) from the run spec, set per branch kind. Temperature 0 means greedy. Random draws come from Philox-4x32-10 keyed by (seed, query_id, branch_id, position) (ADR-0003, ADR-0009):
  - Philox key = the 64-bit seed. Counter = (query_id: u32, position: u32, branch_id: u64), where `query_id` is the run spec's unsigned 32-bit query index and `position` is the absolute sequence position.
  - `branch_id` = 0 for the main sequence. For a side branch it is `1<<63 | kind<<56 | variant<<48 | replica<<32 | fork_pos`. Here `kind` (7 bits) is the branch kind (trial answer, probe, exit answer, label answer). `variant` (8 bits) is the index of the inserted string in the run spec's `probe_prompts` or `exit_suffixes`. `replica` (16 bits) counts repeated samples on the same fork. `fork_pos` (32 bits) is the position of the last prefix token.
  - The layout is part of the run-spec schema: changing it changes every side-branch draw.
  - `position` is the position of the token being drawn, so the first output token after an n-token prompt draws at position n. Philox's four 32-bit output words are counted from the first, and the draw is u = (word 0 >> 8) / 2^24, in [0, 1). The reference is `edgeexit/oracle/sampling.py`, whose Philox matches cuRAND's `curand_Philox4x32_10` on known-answer vectors.
- Turning logits into a token follows HF's warper order: temperature, then top-k, then top-p, then a draw over the kept tokens. `nanoinfer/kernels/sample.h` implements it:
  - z' = z / T. Top-k keeps every token with z' at least the k-th largest z', so a tie at the k-th place is kept whole. Top-p then keeps the fewest most likely tokens whose probability is at least top_p of what top-k kept.
  - The draw takes the first kept token, in token-ID order, at which the cumulative kept weight exceeds u × the total kept weight.
  - Deviation from HF: a tie at the top-p boundary is kept whole. HF sorts, so which tied tokens it keeps depends on its sort.
  - Greedy (temperature 0) is the argmax, and a tie goes to the lowest ID. A temperature so small that the largest z' overflows FP32 is greedy too, its limit.
  - A -inf logit is never kept. A row whose logits contain a NaN or +inf, or have no finite value, gives token -1.
- KV fork for side branches (DEER trial answers, Dynasor probes, exit answers): the side branch reuses the prefix KV and never writes into the main sequence's cache. `nanoinfer/runtime/kv_cache.h` implements it (ADR-0010):
  - The cache has entries (one per token) for each main sequence, and scratch entries for a fixed number of side branches, all allocated once. A side branch reads positions up to its fork from its main sequence's entries, without copying them, and writes its own tokens to scratch entries. Discarding it returns the scratch entries.
  - Only the address of a token changes, never the order of a sum. So a side branch gives the bits that the same tokens give when appended to the main sequence, and the main sequence's logits are bitwise identical with or without side branches.
  - The main sequence can go on decoding while a side branch lives. Writing at or before the fork of a live branch is refused, because it would change that branch's prefix.
  - Every write is checked before it runs, and recorded once it has run: no gap after the last token, nothing past the sequence's entries, nothing into a branch's shared prefix. `kv_store` also drops any row whose position is outside its sequence's own entries, so a side branch cannot change another sequence even if a check were missed.
  - A side branch forks only from a main sequence, not from another side branch.
- Side branches that decode (`nanoinfer/runtime/side_branches.h`, #24): up to 16 branches of one main sequence, forked at any positions, run as a static batch. Each starts with its inserted string, then decodes with its kind's settings and its own branch ID. The batch changes no bit, so the signal pass can probe many checkpoints at once and get what an online run gets one at a time.
- Hidden states: `CausalLm::keep_hidden()` keeps those of chosen layers at every forward pass. Layers are numbered as Hugging Face's `hidden_states`: 0 is the embeddings, k the output of decoder layer k, and the last one is after the final norm.
- Phase timing with CUDA events: prefill, decode, probe, answer.

### 4.4 Determinism contract (ADR-0003)

For a fixed (checkpoint, run spec, query, seed), the logits at every position are bitwise identical whatever the batch size and the sm_89 device. Kernels on the decode path:
- use a reduction order that does not depend on batch size, grid size, or SM count;
- use no atomics in reductions;
- choose no split-K or tile shape at runtime based on batch size or the hardware.

Any kernel that cannot meet this is not allowed on the decode path. Prefill may use a different kernel only if the resulting KV cache and logits are still bitwise identical to processing the same tokens through the decode path; otherwise prefill uses the decode kernels.

The engine prefills through the decode kernels: each call takes up to 16 consecutive prompt positions as its rows (§4.7), and gives the same bits as 16 decode steps.

### 4.5 Memory budget (6 GB measurement GPU, 32K context, batch 1)

Rough estimates from `config.json` shapes, to be replaced by measured values. The R1-Distill weights are measured: `nanoinfer generate` prints 1554 MiB for W4-AWQ and W4-GPTQ (#16). Their embeddings and LM head are two separate BF16 tensors.

| Model | Weights W4 (LM head BF16) | KV BF16 @ 32K | Fits? |
|---|---|---|---|
| R1-Distill-Qwen-1.5B | 1.63 GB (measured) | ≈ 0.94 GB | yes (B ≈ 4 for trace generation) |
| Qwen3-1.7B | ≈ 1.3 GB | ≈ 3.7 GB | yes, B = 1 |
| OpenReasoning-Nemotron-1.5B | ≈ 1.1 GB | ≈ 0.94 GB | yes |
| Nemotron-Nano-4B | ≈ 3.4 GB incl. untied embeddings | ≈ 4.3 GB (≈ 2.1 GB with FP8 KV) | only with FP8 KV |

### 4.6 Loading a model

`nanoinfer_core` (`nanoinfer/src/io/`, and the config and tensor layout in `nanoinfer/src/model/`) has no CUDA dependency, so CI builds and tests it. The upload to the device and the model graphs live in the CUDA library.

- **Config.** `config.json` gives every shape: hidden size, intermediate size, layers, heads, KV heads, `head_dim` (Qwen2 may omit it: hidden size / heads; Qwen3 must give it), vocabulary, maximum positions, `rms_norm_eps`, `rope_theta`, and tied embeddings. Shape fields are required, even those transformers could default, so a truncated config cannot load as a different model; other fields take the defaults of `Qwen2Config` and `Qwen3Config`, which are the same. `model_type` must be `qwen2` or `qwen3` until the Llama graph exists (N3). Features the engine does not implement are refused, not ignored: `rope_scaling`, `rope_parameters` (where newer transformers puts `rope_theta`), `use_sliding_window`, `use_mrope`, a `layer_types` entry other than `full_attention`, any `hidden_act` other than `silu`, and `attention_bias` in a Qwen3 model. A `quantization_config` must be one that `edgeexit.quant` writes (§4.2): compressed-tensors, on every Linear layer but the LM head, with no KV cache quantization. W4 and W3 are `pack-quantized`: INT4 or INT3 in groups of 128, with no activation quantization. `symmetric` says whether there are zero points, which only W4 may have. FP8 is `float-quantized`: FP8 weights with a static scale per output, and FP8 inputs with a dynamic scale per token, both symmetric.
- **Weight files.** Safetensors files are mapped with `mmap`. If the model directory holds `model.safetensors`, that is the only file read; otherwise `model.safetensors.index.json` names the shard of every tensor, and each shard must hold exactly the tensors it is assigned (the order transformers uses). The reader is strict: tensors must tile the data section with no gap, overlap, or trailing bytes, and an unknown key or dtype, or a duplicate JSON key, is an error.
- **Layout check.** The expected tensors, with their shapes, are derived from the config (`file_tensor_specs`). Loading fails, reporting how many problems there are and the first 20 in full, on a missing tensor, an unexpected tensor, a wrong shape, a wrong dtype, or a `weight_shape` that is not the shape of its layer's packed weights. A tied model may hold `lm_head.weight` only if it equals the embeddings bit for bit, as in Qwen3-1.7B's own weight files; that copy is not uploaded.
- **Device layout.** All tensors go into one device allocation, in spec order (embeddings, each layer, final norm, LM head), each at a 256-byte aligned offset, with zero padding. Each tensor keeps its file layout: `[out_features, in_features]` row-major for linear weights. A kernel that needs another layout repacks at load time, and that is recorded here:
  - **W4 linear layers** (`nanoinfer/kernels/w4_layout.h`): `weight_packed` is uploaded as it is, `[out, in / 8]` 32-bit words. The scales, and the zero points (which the file packs down each column), are joined into `weight_groups`: `[out, in / 128]` entries of a BF16 scale and a 16-bit zero point (0 for a symmetric model).
  - **W3 linear layers** (`nanoinfer/kernels/w3_layout.h`) are not repacked: `weight_packed` is `[out, in / 128 × 12]` 32-bit words, each row a little-endian stream of 3-bit integers, and `weight_scale` is `[out, in / 128]` in BF16.
  - **FP8 linear layers** are not repacked: `weight` is `[out, in]` E4M3 bytes and `weight_scale` is `[out, 1]` in BF16. Loading fails if a weight is NaN.
- **Tied embeddings.** The LM head is the embedding tensor.
- **Checksums.** `nanoinfer/io/sha256.h` computes the file SHA-256 that manifests record (`checkpoint_sha256`, §6.1).

### 4.7 Kernels

Public headers are in `nanoinfer/include/nanoinfer/kernels/`. `kernel.h` states the rules they share, and each kernel's header states its exact reduction order.

| Kernel | Computes | Reduction order depends on |
|---|---|---|
| `embedding` | row gather | — (exact copy) |
| `rmsnorm` | RMSNorm, and QK-norm (Qwen3) | row width: hidden size, or `head_dim` for QK-norm |
| `rope`, `rope_inv_freq` | rotary embedding; frequencies, once per model | — (no reductions) |
| `gemv` | linear layers (BF16 output) and the LM head (FP32 logits) | input size |
| `gemv` for W4 (`gemv_w4.h`) and W3 (`gemv_w3.h`) | linear layers with W4 or W3 weights (BF16 output) | input size |
| `gemv` for FP8 (`gemv_fp8.h`) | linear layers with FP8 weights (BF16 output), on an input from `fp8_input` | input size |
| `fp8_input` | the FP8 quantization of a linear layer's input, by the rule of §6.8 | — (integer maximum over the row, then elementwise) |
| `mlp` | SiLU-gated MLP, from three `gemv` calls in any of the formats | input sizes |
| `attention` | causal GQA over the KV cache, for prefill and decode | the row's position, head dimension (not where tokens are stored) |
| `kv_store` | writes keys or values into a sequence's own entries of the KV cache | — (exact copy) |
| `residual_add` | residual connection | — (no reductions) |
| `argmax` | greedy token; a tie goes to the lowest ID | — (exact comparisons) |
| `softmax_entropy` | log-sum-exp and entropy in one pass over the logits | vocabulary size |
| `sample` | token from temperature, top-k, top-p, and the Philox draw; its logprob | vocabulary size |
| `logit_hash` | 64-bit hash of a row of logits, for bitwise comparison (T3, T4); runs only when asked for, never on a measured path | — (exact integer sum) |

- **Rows.** A row is one (sequence, position) pair, except in QK-norm, where `rmsnorm` takes each head of each pair as a row (§4.8). `gemv`, `mlp`, `fp8_input`, and `attention` take up to 16 rows per call (`kMaxRows`); the others take any number. Decode passes one row per sequence of the static batch, prefill passes consecutive positions of one prompt. A row's result never depends on the other rows.
- **Quantized layers.** `linear.h` picks the kernel of a layer's format. W4, W3, and FP8 share one kernel (`src/kernels/gemv_quantized.cuh`), and so one reduction order, and differ only in how a chunk of weights is read. It takes 16 inputs at a time and adds `scale × Σ w × x`, where `w` is `q − zero` or the FP8 value. `w` is exact in FP32, so no weight is rounded.
- **FP8 inputs.** The graph quantizes each input of FP8 layers once, with `fp8_input`: the normed hidden state for Q, K, and V, the attention output for `o_proj`, the normed hidden state for the gate and up projections, and the gated product for `down_proj`. The layer reads BF16(y × s), as compressed-tensors defines it, not the FP8 value y itself. So the kernel multiplies in FP32 and uses no FP8 matrix instructions.
- **Value types.** Activations between kernels are BF16, and arithmetic is FP32. Logits are FP32. `softmax_entropy` sums in FP64. `sample` finds the top-p threshold with FP32 masses and draws with an FP64 cumulative sum.
- **KV cache layout.** One entry per token, `[entries, kv_heads, head_dim]` per layer, keys already rotated. Each row of a kernel call names its sequence's `KvSequence` (`kv_layout.h`): a sequence reads positions before `shared` from another sequence's entries, and keeps later positions in its own entries. `attention` takes an upper bound on the sequence length, which sets only the grid size, so captured graphs can use length buckets. Positions and `KvSequence` are read on the device.
- **Reduction constants.** The softmax chunks (64 tokens in `attention`, 1024 logits in `softmax_entropy`), the load groups, the thread counts of reductions, and the 16-way threshold search in `sample` are compile-time constants. Changing one changes every trace.
- **Compiler flags.** CUDA code compiles with `-fmad=false`, and kernels call `fmaf()` where they want a fused multiply-add. Otherwise the compiler could fuse differently in the instantiations for different row counts.
- **Bad input is loud.** A token ID outside the vocabulary, or a position at or beyond the length bound, gives a row of NaN. `argmax` gives -1 for a row with a NaN logit, and `sample` for one with a NaN or +inf logit. `kv_store` drops a row whose position is outside its sequence's own entries. `attention` gives NaN for a position past its sequence's entries.

### 4.8 Decoder graph

`nanoinfer/model/causal_lm.h` runs the graph of Qwen2 and Qwen3 (#19) with BF16 activations, and with BF16, FP8, W4, or W3 linear layers as `config.json` says (§4.6). The two architectures differ only in attention, as the config says: Qwen2 has biases on Q, K, and V; Qwen3 has none, but has QK-norm: `rmsnorm` over each head's queries and over each head's keys, before RoPE. Each head is one row of that kernel. The LM head is always BF16. `forward()` takes 1 to 16 tokens, each a row, of main sequences or side branches in a `runtime::KvCache` (§4.3). The tokens of one sequence must be one run of consecutive positions. So prefill (16 positions of one sequence) and a static-batch decode step (one position of each sequence) are the same call. Every buffer is allocated once, for a given maximum length. The weights, the KV cache, and the buffers each check free device memory before allocating, and a size that does not fit is refused with the sizes. `nanoinfer generate` checks their sum before it uploads the weights, so a run that cannot fit fails at once, and logs each size. The LM head runs separately, on the rows the caller asks for. All of it runs on the model's own CUDA stream. Decode steps run as CUDA graphs unless the model is made with `Launch::kDirect` (§4.3).

---

## 5. Command-line interfaces

All CLIs take a config file plus overrides, and write outputs together with a manifest (§6.1). These are draft signatures and may be refined during N1–N3, but any change must be recorded here.

| Command | Input | Output |
|---|---|---|
| `nanoinfer generate --spec <runspec> --precision <code> --batch <B> --out <dir>` | run spec, checkpoint | `traces.jsonl` + manifest (#14; details below) |
| `nanoinfer signals --traces <dir> --model <dir> --extractors <list> --out <dir>` | traces, model | signals directory (§6.4) + manifest (#24; details below) |
| `nanoinfer answers --traces <dir> --model <dir> (--requests <file> \| --step-stride <n>) --out <dir>` | traces, model, (query, position, suffix) requests | `answers.jsonl` (cached by key) + manifest (§6.6, #24; details below) |
| `nanoinfer run --spec <runspec> --method <name> --config <cfg> --out <dir>` | run spec, method config | per-query outputs + `measurements.jsonl` |
| `edgeexit-replay --signals <dir> --rules <sweep.json> --out <dir>` | signals, rules file (§6.5) | `decisions.jsonl`, `configs.jsonl` + manifest (§6.5) |
| `python -m edgeexit.runspec build --model <name> --benchmark <name> \| --all [--prompt-variant <name>] [--out <dir>] [--replace]`; `python -m edgeexit.runspec check <dir>...` | `configs/` (named model and benchmark, not a single file) | `data/runspecs/<model>/<benchmark>/` + manifest, or `<benchmark>-<variant>/` for a prompt variant (§6.2); T6 result |
| `python -m edgeexit.oracle [--model <id>] [--revision <rev>] [--out <dir>] [--replace]` | HF checkpoint | `data/golden/<org>--<name>/` (§6.8) |
| `python -m edgeexit.oracle --quantized <dir> [--out <dir>] [--replace]` | quantized model | `data/golden/<org>--<name>--<precision>/` (§6.8) |
| `python -m edgeexit.quant build [--model <name>]... [--precision <code>]... [--root <dir>]` | `configs/quant.yaml`, BF16 snapshot | `data/quantized/<model>/<precision>/` + manifest (§4.2) |
| `python -m edgeexit.quant perplexity [--model <name>]... [--precision <code>]... [--root <dir>] [--out <dir>]` | quantized models | `data/perplexity/<run-id>/results.json` (§4.2) |
| `python -m edgeexit.oracle.greedy --spec <runspec> --traces <file> --out <file> [--threads <n>] [--bf16-device cpu\|cuda]` | run spec, `traces.jsonl` | JSON report; fails on an unexplained mismatch (§6.9) |
| `python -m edgeexit.eval --spec <runspec> --traces <dir>... [--out <dir>]` | run spec, one traces directory per seed | `data/grades/<run-id>/`: `grades.jsonl`, `results.json` (§6.10) |
| `python -m edgeexit.eval.labels --spec <runspec> --answers <dir> [--out <dir>]` | run spec, answers directory | `data/labels/<run-id>/`: `labels.jsonl`, `results.json` (§6.6) |
| `python -m edgeexit.eval.reference --model <name> --sample <benchmark>=<n>... --out <dir> [--skip-thinking] [--seed <n>] [--batch <n>] [--max-new-tokens <n>]` | run specs, HF checkpoint | `config.json`, `reference.jsonl`: HF answers with our grades, for the check by hand (§6.10) |
| `python -m edgeexit.analysis.generate --model <name> --benchmark <name> --seed <n> --run <precision>:<batch>[:direct]... [--minutes <n>] [--max-queries <n>] [--engine <binary>]` | run spec, models | `data/traces/<model>/<benchmark>/<precision>/seed<n>/`, and its timed log `seed<n>.log`; `seed<n>-first<k>` with `--max-queries <k>`; resumes in time slots (#21) |
| `python -m edgeexit.analysis.accuracy <grading run>... [--out <dir>]` | grading runs, `configs/baselines.yaml` | `data/accuracy/<run-id>/`: `results.json`, `table.md`, against published numbers (#21) |
| `python -m edgeexit.analysis.curves requests <decisions>... --out <file>` | decisions | the requests file of `nanoinfer answers`: every distinct exit (#25) |
| `python -m edgeexit.analysis.curves build --grades <run> --decisions <dir>... --labels <run>... [--point <name>=<grading run>]... [--out <dir>]` | grading run of the traces, decisions, graded exit answers | `data/curves/<run-id>/`: `results.json`, `table.md` (§6.12, #25) |
| `python -m edgeexit.probes`, `.fidelity`, `.analysis` | — | offline-tier entry points |

**`nanoinfer generate` in detail** (#8, #10–#14): `nanoinfer generate --spec <dir> --model <dir> --out <dir> [--precision bf16\|fp8\|w4-awq\|w4-gptq\|w3] [--seed <n>] [--greedy] [--max-new-tokens <n>] [--max-queries <n>] [--batch <n>] [--logit-hashes] [--no-cuda-graphs] [--measure [--idle-seconds <n>]]`.
- It decodes the main sequence of each query at `--precision` (default `bf16`), in static batches of `--batch` queries (1 to 16, default 1) taken in run-spec order. The batch size changes no output bit, only the time and the KV cache size: the cache holds `batch` × (longest prompt + token limit) tokens.
- For FP8, W4, and W3, `--model` is a quantized model's directory (§4.2). Its manifest must be of the precision asked for and name the run spec's model and revision, and the SHA-256 of every file it lists must match.
- It samples with the run spec's main settings and the key (seed, query_id, 0, position) (§4.3), or decodes greedily if the temperature is 0 or `--greedy` is given.
- It writes `traces.jsonl` (§6.3) and, last, `manifest.json` (kind `traces`, §6.1). With `--logit-hashes` it also writes `logit_hashes.jsonl`, one record per query: `query_id`, `seed`, and `logit_hashes`. That field holds, for each output token, the `logit_hash` of the logits the token was chosen from, as 16 lowercase hexadecimal digits. The manifest lists every data file in the directory.
- Its decode steps run as CUDA graphs (§4.3), captured before the first query, unless `--no-cuda-graphs` is given; either way gives the same output bits.
- At the end it logs the tokens generated and the wall-clock time from the first prefill to the last token. This rough speed is not a measurement.
- With `--measure` (#13), which needs `--batch 1` and no `--logit-hashes` (§4.7), it measures the idle power first: it lets the GPU settle for `--idle-seconds` (default 10), then measures over as long again. It then measures each query and writes `measurements.jsonl` (§6.7). Measuring changes no output bit.
- Before it loads the weights it hashes them for the manifest's `checkpoint_sha256`. The engine's own SHA-256 takes about half a minute for R1-Distill-Qwen-1.5B's 3.5 GB (an estimate from one timing). The checks that need no manifest run before it.

**Resuming.** While a run goes on, each data file is named `<name>.partial`, and `manifest.json.partial` holds the manifest the run will write, with its start time and no file hashes. A run that stops before its manifest is written, even while it renames its files at the end, can be resumed by running the same command again. The manifest is written to a temporary file and renamed, so a directory never holds part of one.
- The run continues only if the new manifest equals the partial one in every field but `created_at`, the file hashes included. That covers the engine's commit, the weights' hashes, the run spec's manifest, the seed, the sampling settings, the token limit, the device, and which data files are written.
- It then keeps the longest run of complete records that every data file has, each the query at its place in run-spec order, drops the rest, and goes on with the next query. A record cut off as it was written is dropped.
- `--batch` and `--max-queries` may differ: neither changes a trace. Since every query's bits are its own (T3), the resumed files are the bytes an uninterrupted run writes.
- A run with other settings is refused, naming the first manifest field that differs. So is any interrupted run when `--measure` is given: its parts would be measured in different conditions. `.partial` data files left without `manifest.json.partial` are overwritten.

The command refuses:
- a run spec whose main sampling temperature is not 0, unless `--seed` or `--greedy` is given;
- a Hugging Face cache snapshot whose revision is not the run spec's. For any other BF16 model directory it warns that it cannot check;
- an output directory that already holds `manifest.json`, or one of the data files the run writes without a `manifest.json.partial`;
- an interrupted run it cannot resume (above);
- a precision it does not support, or weights that are not of the precision asked for;
- a quantized model that does not match its manifest, or was made from another model or revision than the run spec's;
- `--measure` with a batch larger than 1 or with `--logit-hashes`.

All of these checks and the memory check (§4.5) run in milliseconds, before the weights are hashed. Two checks wait for the hashes: that a quantized model's weights are the ones its manifest lists, and that an interrupted run has the same settings, since the manifest holds the hashes. Everything runs before the weights are uploaded.

**`nanoinfer signals` and `nanoinfer answers` in detail** (#24).
- Both take `--traces <dir>` (from `generate`), `--model <dir>`, `--out <dir>`, `--batch <n>` (side branches decoded at once, 1 to 16, default 16), and `--no-cuda-graphs`. Neither of the last two changes an output bit.
- The run spec is the one the traces' manifest names, by the path recorded there, so run them from the directory the traces were made from (the repository root). The precision is the traces'.
- `--spec <dir>` (#25) uses another run spec in its place, for what probes and exit answers need that the traces' own lacks: new inserted strings, token sets, or side-branch settings. It must have the same model, benchmark, split, queries, prompts, main sampling settings, EOS tokens, and `</think>`, so the traces are also its traces; anything else is refused. The manifest then names this run spec among its inputs. The traces' own run spec must still be there, unchanged, to compare with. So a run spec that has traces is never rebuilt in place: build the new one with `--out`.
- They refuse, before the weights are uploaded: traces or a run spec whose manifest or hashes do not match; weights whose SHA-256 is not the one in the traces' manifest; and a run that does not fit the memory (§4.5).
- `signals --extractors <name@version>,...` runs each trace through the model again and computes the extractors' signals. `--max-queries <n>` takes the first n traces. An interrupted pass resumes as `generate` does.
- `signals --hidden-layers <k>,... --hidden-at <rule>`, with or without extractors, also stores hidden states (§6.4). The rule is `step`, `every_token`, `every_n:<n>`, `cue:<cue set>` (before the cue), or `after_cue:<cue set>`. It refuses traces whose split is not `dev` or `train` (ADR-0005). Such a pass cannot be resumed.
- `answers --requests <file>` generates the exit answer of each distinct key in a JSONL file of `query_id`, `position`, and `exit_suffix_id`. It refuses a query without a trace and a position after `last_exit_pos` (§6.4).
- `answers --step-stride <n> [--exit-suffix <variant>] [--max-queries <n>]` asks instead for the first `step` checkpoint of each trace and every n-th after it, for correctness labels (§6.6).
- The output directory of `answers` is its cache. A run generates only the keys that the directory lacks, and adds them. It refuses a directory made with other traces, settings, engine commit, or device. An interrupted run keeps the batches it finished.

---

## 6. Data contracts (schema v1, draft)

All files are UTF-8 JSONL or raw little-endian binary with a JSON index. Each output directory has a `manifest.json`, and readers refuse to read a schema or provenance mismatch (ADR-0005).

### 6.1 Manifest
`manifest.json`, schema version 1. `edgeexit/manifest.py` reads every kind and writes those the Python tier makes; the C++ tier writes those of traces (below), signals (§6.4), answers (§6.6), and decisions (§6.5) itself.

Every manifest carries:
- `schema_version` (1)
- `kind`: runspec, quantized_model, traces, signals, answers, decisions, or measurements
- `nanoinfer_commit`: the repository commit, with `-dirty` if the tree had changes
- `created_at` (UTC)
- `files`: the SHA-256 of each data file in the directory
- `inputs`: upstream directories, each pinned by the SHA-256 of its `manifest.json`

Fields that each kind adds:

| Kind | Extra required fields |
|---|---|
| runspec | `model_id`, `model_revision`, `benchmark`, `split`, `sources` (dataset and tokenizer repos with their pinned revisions), `libraries` (versions) |
| quantized_model | `model_id`, `model_revision` (the BF16 source), `precision`, `lm_head_dtype`, `checkpoint_sha256`, `quantization` (tool, version, method, ignored layers, and the `quantization_config` written into `config.json`), `calibration` (source, settings, and token-window digest; null for `fp8`), `libraries` |
| traces, answers, measurements | `model_id`, `model_revision`, `precision`, `lm_head_dtype`, `checkpoint_sha256`, `benchmark`, `split`, `seeds`, `sampling` (temperature, top_p, top_k, max_new_tokens), `device` (name, driver, CUDA, SM count) |
| signals | the traces fields, plus `extractors` (name@version list) |
| decisions | `model_id`, `model_revision`, `precision`, `benchmark`, `split`, `seeds`, `extractors` |

The writer refuses unknown fields and missing required fields. It also refuses to overwrite an existing manifest unless told to replace it.

Schema v1 extensions (#15, approved by the author on 2026-12-20): the `quantized_model` kind; FP32 parameter files in golden sets; and the golden index fields `precision`, `manifest_sha256`, and `quantization`, with `input_quantization` in case attrs. Every earlier v1 file stays valid, so the version stays 1.

Schema v1 extensions (#23, approved by the author on 2026-12-30): `trace_index.jsonl` and the optional `exit_positions` in signals (§6.4), and `configs.jsonl` beside the decisions (§6.5). No signals or decisions existed before them, so the version stays 1.

Schema v1 extensions (#24, approved by the author on 2026-12-30): the records of `answers.jsonl` and `labels.jsonl` (§6.6) and of `hidden/index.jsonl` (§6.4). None of these files existed before, so the version stays 1. The author also accepted that the engine does not find step boundaries spelled by two tokens (§6.4, §12).

Schema v1 extensions (#25, approved by the author on 2027-01-01): the run spec fields `brace_tokens` and `prompt_variant` (§6.2). Earlier run specs and their traces stay valid, and a signal or answer pass over such traces can take a newer run spec with `--spec` (§5), so the version stays 1. The author also approved raising the provisional `exit_answer` limit from 512 to 2048 tokens.

Schema v1 extension (#27, approved by the author on 2027-01-02): the run spec field `stop_strings` (§6.2). Earlier run specs and their traces stay valid, as for #25, so the version stays 1.

Schema v1 extension (#28, approved 2027-01-03): the optional key `case_sensitive` in an entry of `stop_strings`, and the entry `dynasor.hesitation` (§6.2). Entries without the key are as before, and a run spec with fewer entries stays valid, so the version stays 1.

The engine writes its traces manifests itself (`nanoinfer/io/manifest.h`, #14), with exactly the fields of the kind, so it needs no field check of its own. `nanoinfer_commit` is the commit the binary was built from, recorded at every build by `cmake/nanoinfer_commit.cmake`, with `-dirty` if the tree had changes then. As in Python's manifests, two builds with different uncommitted changes record the same value, so traces meant for results must come from a clean tree. `created_at` is when the manifest was written, at the end of the run. `checkpoint_sha256` maps each `.safetensors` file of the model to its SHA-256. `seeds` is `[seed]`, or `[null]` without one. `sampling` is what decoding used: the run spec's values, or temperature 0, top-p 1, and top-k 0 when greedy. `device.driver` comes from NVML, and `device.cuda` is the CUDA runtime version. `inputs` has the run spec's directory and, for a quantized model, the model's directory (kind `quantized_model`). The committed `nanoinfer/tests/data/traces/` is the contract: the C++ writer must produce its manifest byte for byte, and `edgeexit.manifest.read_manifest` must read it. Its values are made up.

The manifests of signals and answers (#24) are the traces' own fields, but for `nanoinfer_commit` and `device`, which are those of the pass, and `inputs`, which has the traces and then the traces' inputs, with the run spec given by `--spec` in place of theirs (§5). For signals, `sampling` is that of the traces; for answers it is that of the exit answers. The committed `nanoinfer/tests/data/signals/` and `nanoinfer/tests/data/answers/` are their contracts, as above.

A reader refuses:
- another schema version or kind;
- a field that differs from what the caller expects, such as `model_revision`;
- a listed file that is missing or whose hash changed;
- if asked, an input whose manifest changed since this one was written.

### 6.2 Run spec
Built by `python -m edgeexit.runspec build` into `data/runspecs/<model>/<benchmark>/`. Each directory holds `queries.jsonl`, `runspec.json`, and `manifest.json` (kind `runspec`). Inputs come from the configs, each pinned to a Hub revision:
- `configs/models/<model>.yaml`: chat template settings, reasoning mode, and main-sequence sampling, all taken from the model card, plus the benchmarks the model runs (ADR-0007: Nemotron-Nano-4B runs MATH-500 and GPQA-Diamond only);
- `configs/benchmarks.yaml`: dataset sources and user-prompt templates;
- `configs/runspec.yaml`: the strings methods insert or watch for, and the side-branch kinds.

**`queries.jsonl`**, one record per query, in source order:
- `query_id`: the u32 index used in the Philox key (§4.3)
- `source_id`: the query's ID in the dataset
- `prompt_ids`: the chat template rendered to text, then tokenized without adding special tokens
- `gold_answer` and `meta`: for grading and analysis only; the engine never reads them

**`runspec.json`**, the global fields:
- `query_count`.
- `model`: the model, its revision, its template settings and reasoning mode, and the chat template's SHA-256.
- `benchmark`: the dataset source and the prompt template.
- `vocab_size` and `eos_ids` (from `generation_config.json`).
- `think_end_ids` and each entry of `answer_delimiters`: every tokenization of the string found between a fixed set of neighbouring characters. Each tokenization is listed as an alternative ID sequence, and may include characters that BPE merged in from its neighbours. When `</think>` is a special token there is one alternative; when it is plain text, as for the Nemotron models, there are many.
- `step_boundary_ids`: every ordinary token whose text contains `"\n\n"`. Two consecutive tokens that together spell `"\n\n"`, such as two `"\n"` tokens, are not listed, and the engine does not find them (§6.4, §12).
- `cue_ids`: for each cue, the matching single tokens plus its multi-token spellings. A `word` cue matches a token whose text, without surrounding spaces and trailing punctuation, equals the word; a `substring` cue matches a token whose text contains it.
- `brace_tokens` (#25): every ordinary token whose text has a brace, as `[id, low, net, keep]`. They tell the engine where a `\boxed{` closes. `low` is the lowest brace depth within the token and `net` the depth after it, both relative to the depth before it; `keep` is null unless there is text other than braces and spaces before the token's last `}`; then it is the first token of the vocabulary with the same text up to that `}`, which stands for all of them. Every brace counts, escaped or not. Run specs from before #25 lack this field.
- `prompt_variant` (#25): only in a run spec built with `--prompt-variant`: the `name`, `text`, and `source` of the entry of `prompt_variants` in `configs/runspec.yaml` that ends every prompt. The text opens the think block itself, and that part is left out if the chat template has opened it. Its traces have no `</think>` of their own, so `think_end_pos` is null and the whole output is graded (§6.10).
- `cue_sets`: which cues each method watches. `dynasor_hesitation` is no longer read (#28): `stop_strings` took its place, and it stays so that earlier run specs still pass T6.
- `stop_strings` (#27): strings at whose first occurrence in its own text a side branch stops, such as `deer.trial_answer`. Each entry has its `name`, `strings`, and `source`, and a table that finds them over token IDs (ADR-0006), since a string can start in one token and end in another. `states` counts the states; the first is 0. `tokens` holds rows of a token's ID and the next state from each state, where -1 means that a string has occurred. A token without a row leads to state 0, and a special token changes nothing, since it is left out of the text. An entry with `case_sensitive: false` (#28), such as `dynasor.hesitation`, has strings in lowercase and finds them in any case. Entries are only ever appended; an extractor that needs one that is missing says so. Run specs from before #27 lack this field.
- `probe_prompts` and `exit_suffixes`: inserted strings with their source, each tokenized once on its own (ADR-0006). At most 256 entries each. Each entry's `variant` is its index in its list, which goes into the side-branch ID (§4.3); entries are only ever appended.
- `sampling`: settings for `main` and for each side-branch kind (`trial_answer`, `probe`, `exit_answer`, `label_answer`; ADR-0009).
- `branch_kind_codes`: the 7-bit `kind` value of each side-branch kind.

### 6.3 Trace
`traces.jsonl`, written by `nanoinfer generate` (§5) with a `manifest.json` of kind `traces`. One record per (query, seed), in run-spec order: `query_id`, `seed` (null when decoding greedily without one), `output_ids` (ending with the EOS token if there was one), `sampled_logprobs`, `finish_reason` (eos | max_tokens), `think_end_pos`.

`think_end_pos` is the index in `output_ids` of the first token of the first match of any of the run spec's `think_end_ids` spellings of `</think>`, or null if none occurs. Only the output is searched, never the prompt. Where two spellings match, the one that starts first wins. A spelling that holds characters BPE merged in from a neighbour (§6.2) starts at its first token, which may also hold text before `</think>`.

`sampled_logprobs[i]` is the natural log of the probability of `output_ids[i]` under the model's own distribution: softmax of the raw logits, at temperature 1, with no top-k or top-p. It does not depend on the sampling settings, so traces sampled with different settings can be compared; the probability under the truncated distribution follows from the logits if a method needs it. It is computed as z[token] − logsumexp(z), with the log-sum-exp from `softmax_entropy`.

### 6.4 Signals
A signals directory holds `manifest.json` (kind `signals`), `trace_index.jsonl`, and one file per extractor version, `signals/<name>@<version>.jsonl`. `nanoinfer signals` (#24) writes it, and `nanoinfer/replay/signal_dir.h` (#23) reads it. The committed `nanoinfer/tests/data/signals/` is an example with made-up values. The data files are a function of the traces, the model, and the extractors: a second pass writes the same bytes, and the manifests differ only in `created_at`.

**Extractors** are named in a registry (`nanoinfer/signals/extractor.h`) as `name@version`. A change that changes a value needs a new version. An extractor says where its checkpoints go, and gets everything it asks of the model through a probe object that counts the cost. The methods' extractors come with their own issues (#26–#29). There are:
- `next_token_entropy@1`: the entropy of the model's next token at every token. It is for analysis and is no method's signal.
- `deer@1` and `deer_paper@1` (#27): before each cue of the cue set `deer` ("Wait"), the confidence of a greedy trial answer after the probe prompt `deer.inducer` (`deer.inducer_gpqa` on GPQA). The answer ends where one of the stop strings `deer.trial_answer` occurs, at an EOS, or after the 20 tokens of a `trial_answer`. Its confidence is the mean probability of its tokens without the first, which the code skips: the `{` after `\boxed`, or a token that starts with it, such as `{\`; it is 0 if there is no other token. `deer@1` takes the arithmetic mean and only the first 10 cues of a trace, as the code does; `deer_paper@1` takes the geometric mean at every cue, as the paper does. They are the signals of DEER (§7). They need `stop_strings`. Running both probes the first 10 cues twice.
- `eat@1` (#26): at every step boundary, the entropy in bits of the next token after the probe prompt `eat.prefix`, at temperature 0.6 and over the full vocabulary. Its side branch runs the prompt and decodes nothing. It is the signal of EAT (§7).
- `dynasor@1` (#28): after every 64 tokens, the answer of a sampled probe (kind `probe`: temperature 0.6, top-p 0.95, at most 20 tokens) after the probe prompt `dynasor.probe`, which ends in `\boxed{`. The value is the tokens in the box, as for `answer_stability@1`. It is empty if the probe's text holds one of the stop strings `dynasor.hesitation`, before or after the box closes and also inside another word ("know" holds "no"), as in the code. So a probe goes on after its box closes, and stops early only at a hesitation word, after which its answer cannot count. It is the signal of Dynasor-CoT (§7), and needs `brace_tokens`, `stop_strings`, and traces with a seed.
- `answer_stability@1` (#25): after every 64 tokens, a greedy trial answer after Dynasor's probe prompt, which ends in `\boxed{`. The value is the tokens in the box (`nanoinfer/signals/boxed_answer.h`): up to the first `}` without a `{` of its own, as in the Dynasor code. The closing token is left out, so that `}` and `}.` end the same answer, unless `keep` says that it may hold text of the answer; then the token that `keep` names takes its place, so that `)}` and `)}.` also give one answer. The probe stops where the box closes, and pays for no token after it. A box that is empty, or still open after the 20 tokens of a `trial_answer`, gives an empty value. It needs `brace_tokens`.

**Checkpoints** (`nanoinfer/signals/checkpoints.h`):
- `step`: after each token of the run spec's `step_boundary_ids`. A `"\n\n"` that two tokens spell together is **not** found, since the run spec does not say which tokens end or start with a newline (§6.2, §12);
- `cue`: before each occurrence of a cue of a cue set, or after it with the exit before the cue. An extractor may take only the first ones of a trace. A position has one checkpoint, however many cues match there; one after a cue exits before the longest cue that ends there;
- `every_n`: after every n output tokens;
- `every_token`: after each output token.

**Positions** count output tokens: position p stands after the first p output tokens. A checkpoint before output token i is at position i, and one after it is at i + 1.

**`trace_index.jsonl`**, one record per trace: `query_id`, `seed`, `last_exit_pos`. `last_exit_pos` is the last position at which a method can still exit: `</think>` is not complete within the first p tokens, and the trace has a token after them. For a one-token `</think>` it is `think_end_pos`, or the output length minus 1 if the trace has none. Rules that read no signal need this file, since they have no signal file to say where a trace ends.

**`signals/<name>@<version>.jsonl`**, one record per trace, in the order of the trace index:
- `query_id`, `seed`, `checkpoint_kind`.
- `positions[]`: the checkpoints, increasing, none after `last_exit_pos`.
- `values[]`, one per checkpoint: a float score, or a trial answer as a list of token IDs. A file holds only one of the two. An empty list is a probe that gave no usable answer.
- `exit_positions[]`, optional: where an exit at each checkpoint would cut the trace, at or before the checkpoint. It is absent if that is the checkpoint itself. ROM triggers at a token and exits at the previous newline or sentence boundary; LYNX scores a cue token once it is emitted, and exits before it.
- `probe_tokens`, `probe_forwards`: the extractor's probe cost counters, as an online run would pay them. `probe_tokens` counts the tokens run through the model on side branches: the inserted ones, and the decoded ones but for the last, which is chosen and never run. `probe_forwards` counts the forward passes for them: one per 16 inserted tokens, then one per decoded token. Neither depends on how many checkpoints the pass probes at once. Replay does not read them.

Other small vectors, such as the entropy bounds of EAT + BEP, are not supported yet; they come with BEP (#39).

A score is written as the shortest text that reads back to the same float. Replay turns it back into that float, so that it compares the number an online run has.

Per-token extractors (ROM) store one value per generated token up to `last_exit_pos`.

**Hidden states**, for the dev/train split only (ADR-0005). `hidden/<layer>.bf16.bin` holds little-endian BF16 rows, one per checkpoint, each the hidden state of the last token before the checkpoint; layers are numbered as in §4.3. `hidden/index.jsonl` has one record per trace: `query_id`, `seed`, `checkpoint_kind`, `positions[]`, `exit_positions[]` (optional, as above), `first_row` (the row of its first checkpoint in every layer's file), and `width` (the values per row). No run spec has a dev or train split yet; the split comes with probe training (#29).

### 6.5 Exit decisions
`edgeexit-replay` (#23) applies stopping rules to a signals directory (§6.4). The rules are those of `exitrules` (`exitrules/rules.h`), which online runs link too (ADR-0004).

**Rules file.** JSON, so that reading it needs no new dependency. `rules` is a list of entries. An entry gives a rule, the extractor it reads as `name@version`, the exit suffix as its variant in the run spec (§6.2), and every parameter of the rule. No parameter has a default. A parameter given as a list takes each of its values, and an entry stands for every combination, the last parameter changing fastest:

```json
{"rules": [
  {"rule": "never"},
  {"rule": "budget", "exit_suffix_id": 0, "tokens": [1024, 2048, 4096]},
  {"rule": "ema_variance", "extractor": "eat@1", "exit_suffix_id": 0, "alpha": 0.2,
   "delta": [0.5, 0.25, 0.125], "from_first": false, "debias": true, "warmup": 0}
]}
```

| Rule | Parameters | Exits | Used by |
|---|---|---|---|
| `never` | — (and no `exit_suffix_id`) | never | full CoT |
| `budget` | `tokens` | after that many output tokens; reads no signal | budget forcing |
| `k_identical` | `k` | the last k trial answers are equal as token IDs and not empty | answer stability, Dynasor-CoT |
| `threshold` | `threshold` | score > threshold | DEER, linear probe, ROM |
| `ema_variance` | `alpha`, `delta`, `from_first`, `debias`, `warmup` | the exponential moving variance of the score is below `delta`, but not at the first `warmup` checkpoints | EAT |
| `conformal` | `max_nonconformity` | 1 − score ≤ `max_nonconformity`, the conformal quantile found in calibration | LYNX |

EAT's paper and code differ (`research/core-papers.md`). The paper's rule is `from_first` false, `debias` true, `warmup` 0. The code's is `from_first` true, `debias` false, `warmup` 26: its `min_distance` of 25 does not count the first checkpoint. One deviation remains: the code reports the checkpoint before the one whose variance met the bound, and ours exits at the one that met it, since an online run cannot go back. The fidelity check (§8) measures what that changes.

**Output.** A directory with a `manifest.json` of kind `decisions`, whose `extractors` are those the rules read. The committed `nanoinfer/tests/data/decisions/` is the contract: the C++ writer must produce it byte for byte, and `edgeexit.manifest.read_manifest` must read it. Its decisions were worked out by hand.
- `configs.jsonl`: one record per config: `config` (its index), `rule`, `extractor`, `exit_suffix_id`, `params`.
- `decisions.jsonl`: one record per config and trace: `query_id`, `seed`, `rule`, `config`, `exit_pos` (the output tokens kept, or null for no exit), `exit_suffix_id` (null for no exit), `checkpoints_evaluated`. The last counts the checkpoints whose signal the rule read, up to and including the one where it exits; it is 0 for a rule that reads none.

**What an online run must do to decide the same** (T5, #31):
- show the rule only checkpoints up to `last_exit_pos`: none once `</think>` is complete, and none after the last token the limit allows. A `</think>` of several tokens is complete at its last one, while `think_end_pos` is its first;
- for a rule that reads no signal, show it every position from 1;
- call `reset()` before each query, and exit at `exit_position`.

**Refusals.** Replay refuses, before it writes anything: an output directory that has a manifest; another schema version or kind; a manifest without a field of its kind; an extractor version the signals do not have; a file it reads whose SHA-256 changed; an upstream directory whose manifest changed; a record that does not fit its trace; and a rule that cannot read its extractor's kind of value. The upstream path is taken as the manifest records it, so run replay from the repository root; if no manifest is there, it cannot be checked, and replay says so. Files that no rule reads are not hashed.

### 6.6 Exit answers and correctness labels
**Exit answers.** `nanoinfer answers` (§5, #24) writes `answers.jsonl` and a manifest of kind `answers`. One record per answer, in increasing order of its key: `query_id`, `seed`, `position` (the output tokens kept, §6.4), `exit_suffix_id` (the variant in `exit_suffixes`), `output_ids` (what follows the exit suffix, ending with the EOS token if there was one), and `finish_reason` (eos | max_tokens). The key is (`query_id`, `position`, `exit_suffix_id`): one directory holds the answers for one traces directory, so one seed. The bytes depend only on the keys, not on the runs that added them. Answers use the run spec's `exit_answer` settings. Adding answers changes the manifest, so what was graded from the smaller directory no longer matches it.

**Correctness labels** are used for calibration analysis (AUROC, ECE) and for exit regret. An exit answer is generated and graded at every `step` checkpoint of the eval traces, possibly with a stride (`nanoinfer answers --step-stride`). The stride is fixed after the pilot measures the cost (§11, §12).

Keep the answers for labels in a directory of their own, one per stride and exit suffix. An answers directory does not record why each answer was asked for, and answers at the exits of replay, which are not all `step` checkpoints, would bias the labels.

`python -m edgeexit.eval.labels` grades every answer of an answers directory into a new run directory `data/labels/<run-id>/`, without a `manifest.json` (as for grades, §6.10):
- `labels.jsonl`: one record per exit answer: its key and `seed`, `answer`, `answer_method`, `correct`, `grading_error`, `answer_tokens`, `finish_reason`.
- `results.json`: the inputs with their manifests' SHA-256, the SHA-256 of `labels.jsonl`, the commit, the library versions, and the summary.

An exit answer is graded by the rules of §6.10, on the text after `</think>` of the exit suffix and the answer together, since a suffix may open the `\boxed{` that the answer closes.

### 6.7 Measurements
`measurements.jsonl`: one record per online query, in query order, written by `nanoinfer generate --measure` (#13) and later by `nanoinfer run` (#31). Online queries run at batch 1. `nanoinfer/measure/` takes the readings; it only reads, and changes no GPU setting (§11). `edgeexit/analysis/measurements.py` reads the file and refuses a missing or unknown field or a value of the wrong type. The committed `nanoinfer/tests/data/measurements.jsonl` is the contract: the C++ writer must produce it byte for byte, and the Python reader must read it. Its values are made up.

Each record has:
- `query_id`, `seed` (the run's `--seed`, as in `traces.jsonl`; null if it had none), `prompt_tokens`, `output_tokens`.
- `time_ms`: the time of each phase, `prefill`, `decode`, `probe`, and `answer`, from CUDA events in the legacy default stream. Such an event is recorded only once the work queued before it, in every blocking stream (the model's included), is done. So a phase runs from the end of one phase's work to the end of its own, on the GPU's clock, not the time the host took to queue it. It is elapsed time, not busy time: it includes the gaps where the GPU waits for the host, such as each decode step reading its token back.
  - Prefill runs from the start of the query, after its buffers are allocated, until its first output token is chosen, that token's LM head and sampling included. Decode runs from then until the last token is chosen.
  - `probe` and `answer` stay 0 until online runs probe and answer (#31). Their kernels run outside the forward graphs (§4.3), so their time can go to their own phases.
- `wall_ms`: the host's steady clock over the same window as the energy. The window starts once the GPU has finished all earlier work, and ends once it has finished the query's.
- `energy_mj`: the difference of NVML's total energy counter (`nvmlDeviceGetTotalEnergyConsumption`) over that window.
- `idle_power_mw`: the run's idle baseline, measured once, before the first query. It is the counter's rate over `--idle-seconds`, with the model loaded and the GPU idle. It is taken after the GPU has rested for as long again, since a GPU that has just worked draws more while its clocks come down. A later change of the GPU's idle power, as it heats up, is not followed. The energy above idle is `energy_mj − idle_power_mw × wall_ms / 1000`. The analysis reports both totals (RESEARCH_PLAN.md §6.5).
- `gpu`: a summary of NVML samples taken at the start, every 100 ms from a thread of the engine's own, and at the end:
  - `samples`;
  - `temperature_c` (`start`, `max`, `end`);
  - `sm_clock_mhz` (`min`, `mean`, `max`);
  - `memory_clock_mhz` (`min`, `max`);
  - `power_limit_mw`: the enforced limit at the start, or null where NVML does not report it;
  - `clocks_event_reasons`: every reason NVML gave in any sample for running below the highest clock. These are NVML's names in snake case, such as `gpu_idle`, `sw_power_cap`, and `sw_thermal_slowdown`; a bit the engine does not know is written in hexadecimal;
  - `peak_memory_used_bytes`: the device memory in use, the largest sample. It counts the whole device, other processes included. The engine's own memory is fixed before the first query and logged (§4.5).

If a query's energy gives a mean power above 1.5 times the power limit, a warning is logged: the counter must have jumped. The counter moves in steps, about every 100 ms on the measurement GPU, so the energy of a short query is coarse; T9 compares totals over many queries.

`nanoinfer generate --measure` writes `measurements.jsonl` beside its traces, and the traces manifest lists it among its files (§5). `nanoinfer run` (#31) will write a manifest of kind `measurements`.

### 6.8 Golden files
Reference tensors for T1 and T2, written by `edgeexit.oracle` and read by `nanoinfer/testing` (ADR-0002). One golden set per model lives at `data/golden/<org>--<name>/` (git-ignored). Regenerate it with one command:

```bash
uv run --group ml python -m edgeexit.oracle --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

- The generator supports the Qwen2 and Qwen3 architectures.
- The default model's revision is pinned in `edgeexit/oracle/__main__.py`. For another model, pass the `--revision` that `configs/models/` pins, or the tests will not find the weights.
- The generator refuses a non-empty output directory. `--replace` writes the new set beside the old one and swaps it in only when it is complete, so a failed run keeps the old set.

**Reference.** The reference is HF Transformers' own module code, run on the CPU in FP32. It uses the BF16 checkpoint weights upcast exactly, eager attention, a fixed `torch` thread count, and `torch.use_deterministic_algorithms(True)`. Rerunning the same command with the same machine, thread count, and library versions gives byte-identical files. The index records the command, so a different `--out` changes only that line. `softmax_entropy` is not HF code and is the one exception to FP32: its reference is computed in FP64 and rounded to FP32, because FP32 sums over a full vocabulary drift by more than the tolerance below. Its `attrs` record this as `reference_dtype: float64`.

**Inputs and cases.**
- Op-case inputs are seeded draws rounded to BF16, so a kernel sees exactly what the reference saw. The logits fed to `softmax_entropy` and `sample` are FP32.
- Op cases use the layer-0 weights of the real checkpoint.
- The op cases are `embedding`, `rmsnorm`, `rope` (positions from 0), `rope_long` (positions up to 32767), `attention_prefill`, `attention_decode` (causal GQA), `residual_add`, `q_proj` (a linear layer, with a bias in Qwen2), `mlp` (SwiGLU), `lm_head` (full vocabulary), `softmax_entropy` (log-sum-exp, and entropy in nats), `sample` (the Philox words, the kept-token count (tokens HF leaves finite), and the token, for rows of sampling settings and keys), and `logit_hash` (the hash of rows of logits, special values included). A Qwen3 set adds `q_norm` (QK-norm of the queries, one row per head).
- Activations use the layout `[tokens, heads, head_dim]` or `[tokens, hidden]`, with batch 1.
- There is one model case per fixed prompt, `model/<prompt>`. It stores the prompt `ids`, all-position `logits`, and `hidden`, the last layer after the final norm.

**Tolerance.** Each expected output is also computed by the same HF code in BF16. Then:
- `atol` = `tolerance_safety` (4) × the largest gap between the FP32 and BF16 paths.
- `mean_atol` = 4 × the mean gap.
- `rtol` = 0.
- For `softmax_entropy`, whose input is FP32, the gap is measured between two FP32 summation orders instead (`tolerance_basis: fp32-reorder`). Its bounds are never below 4 FP32 ulps of the largest value.
- An output matches if two things hold: `|actual − expected| ≤ atol + rtol·|expected|` for every element, and the mean of `|actual − expected|` is at most `mean_atol`. A NaN never matches.
- The two bounds catch different bugs. For model cases, BF16 drift across all layers makes the largest gap far bigger than the mean gap; compare `lowp_max_abs_err` with `lowp_mean_abs_err` in the index. So the per-element bound is loose, and the mean bound catches a small systematic error that the per-element bound would let through.
- The embedding gather is exact, so its tolerances are 0.
- `logit_hash` is exact (`tolerance_basis: exact`). Its reference is `edgeexit/oracle/logit_hash.py`, written from the definition in `kernels/logit_hash.h`, independently of the C++ code.
- `sample` is exact too (`tolerance_basis: exact`). Its logits come from the LM head on random hidden states after the final norm, so the kept set is a few hundred tokens, as in real decoding. Its reference is HF's warpers in FP32 and an FP64 draw. Each row's logits are redrawn until top_p is at least `margin` (1e-5) in probability from changing the kept set, and each row's position is moved on until u is at least `margin` from every cumulative boundary. The margin is far wider than FP32 rounding in a sum over the kept tokens, so any accurate kernel gets the same tokens.

**Quantized models** (#15). `python -m edgeexit.oracle --quantized data/quantized/<model>/<precision>` writes a golden set for a quantized model of §4.2 to `data/golden/<org>--<name>--<precision>/`. Its cases and tolerance rule are those above.
- The reference reads the compressed-tensors files itself, from the layout the format defines (`edgeexit/oracle/quantized.py`), not through llm-compressor's code.
- Each quantized weight is `(q − zero_point) × scale` per group of 128, or `fp8 × scale` per output channel. These products are exact in FP32, so the FP32 reference uses the model's weights exactly. The BF16 comparison path, which gives the tolerances, uses them rounded to BF16, as a kernel that dequantizes to BF16 does.
- For `fp8`, both paths quantize each Linear layer's input per token as compressed-tensors does, every step in BF16 on the input rounded to BF16. s = BF16(max|x| / 448), or 2^-7 (BF16's epsilon) if that rounds to 0, as it does for a zero row. Then y = BF16(x / s), clamped to [−448, 448] and rounded to E4M3 nearest-even, and the layer reads BF16(y × s). A test checks this rule against compressed-tensors bit for bit. The engine's rule (`kernels/fp8.h`) must reproduce it bit for bit on `nanoinfer/tests/data/fp8_input.json`, which the oracle writes. The `linear` and `mlp` cases record it in their attrs as `input_quantization`.
- Parameter files of dequantized weights are FP32 (dtype 1), since BF16 cannot hold them. Parameters that BF16 holds exactly, such as the embeddings and the LM head, stay BF16.
- The index adds `precision`, the quantized model's `checkpoint_sha256`, its `manifest_sha256`, and its `quantization` record.
- The tolerances of the `mlp` and model cases are too wide to show whether an `fp8` graph quantizes its inputs, so passing T1 and T2 does not show it. `Fp8InputSite` checks each of the four places (§4.7) exactly instead, on a small model.

**Tensor file** (`*.bin`, one tensor per file, little-endian, no padding):

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `EEGT` |
| 4 | 4 | u32 format version (1) |
| 8 | 4 | u32 dtype: 1 = f32, 2 = bf16 (raw bits), 3 = i32, 4 = i64 |
| 12 | 4 | u32 ndim (0–8) |
| 16 | 4 | u32 role: 0 = input, 1 = parameter, 2 = expected output |
| 20 | 4 | u32 reserved (0) |
| 24 | 8 | f64 atol (0 unless expected output) |
| 32 | 8 | f64 rtol (0 unless expected output) |
| 40 | 8 | f64 mean_atol (0 unless expected output) |
| 48 | 8·ndim | u64 dims, outermost first |
| 48 + 8·ndim | … | row-major payload |

A reader rejects a bad magic, version, dtype, role, or ndim, and a file whose size disagrees with its header. C++ tests read these files without JSON.

**Index** (`index.json`, for people and Python):
- `schema_version` (1), `kind` (`golden`), `model_id`, `model_revision` (commit hash), `checkpoint_sha256` (per safetensors file).
- `config`: the shapes used.
- `reference`: device, dtypes, attention implementation, thread count, CPU capability, tolerance rule and safety factor, input seed.
- `libraries`: versions of Python, torch, transformers, numpy, safetensors, and huggingface-hub.
- `prompts`: text, chat template flag, token count.
- `command`.
- `cases[]`: `name`, `op`, `tolerance_basis`, `attrs` (for example `eps`, `theta`, `scale`), and `tensors[]`.
- Each `tensors[]` entry has `name`, `file`, `role`, `dtype`, `shape`, `atol`, `rtol`, `mean_atol`, `sha256`. Parameters also have `param_name`, the HF parameter name, which is also the safetensors tensor name. Expected outputs also have `lowp_max_abs_err` and `lowp_mean_abs_err`, and `atol_floor` when the basis is `fp32-reorder`.
- The index has no timestamp, so that regenerating it is byte-identical.

Parameters are stored once under `params/<param_name>.bin` and shared between cases. Scalar attributes such as `eps` and `theta` live only in the index, and a C++ test reads them with `nanoinfer/io/json.h`. For golden sets, `index.json` plays the role of the manifest.

Changing the tensor file layout means bumping its format version and regenerating the fixture under `nanoinfer/testing/tests/data/`. `tests/oracle/test_cpp_fixture.py` fails until both sides agree.

### 6.9 Greedy check against HF

`edgeexit.oracle.greedy` checks `traces.jsonl` against HF greedy decoding. HF runs once over each prompt plus NanoInfer's output, in FP32 on the CPU, and its most likely token at each position is compared with NanoInfer's. The check also refuses traces that do not stop where greedy decoding would: at the first EOS token, or at one token limit shared by the whole file. So if no position differs, HF greedy decoding gives the same output.

NanoInfer computes at BF16, so near-ties can flip. A mismatch is explained if `margin ≤ tolerance`:
- `margin` is HF's FP32 logit of its own token minus that of NanoInfer's token;
- `tolerance` is 2 × the mean gap, over the vocabulary, between HF's BF16 and FP32 logits at that position (either logit can move by that much). The largest gap would be too loose: at most positions it would also accept HF's second choice.

The command fails if any mismatch is unexplained. The report lists every mismatch with both numbers. It also gives:
- `largest_margin`, over all mismatches;
- `runner_up_explained`, the number of positions where HF's second choice would have been accepted. It says how easily a wrong engine could pass;
- how the check was run: commit, devices, thread count, and library versions. HF's BF16 path runs on the GPU if there is one (`--bf16-device`), because it is slow on a CPU; it affects only the tolerance.

### 6.10 Grades

`python -m edgeexit.eval` (#20) grades the traces of one run spec. It takes one traces directory per seed. They must come from the given run spec (checked by its manifest's SHA-256), cover the same queries, and agree on precision, weights, split, and sampling settings. It writes a new run directory `data/grades/<run-id>/`, with no `manifest.json` (as for perplexity, §4.2):
- `grades.jsonl`: one record per trace, joined to it by (`query_id`, `seed`): `source_id`, `gold_answer`, `answer`, `answer_method` (boxed | stated | concluded | null), `correct`, `grading_error`, `overthinking_stated`, `overthinking_mentioned`, `output_tokens`, `think_end_pos`, `finish_reason`.
- `results.json`: the inputs with their manifests' SHA-256, the SHA-256 of `grades.jsonl`, the commit, the library versions, and the summary.

**Which text is graded.** The text after `</think>`. If a trace ends with an EOS token but has no `</think>`, its whole output is graded. If the token limit cut it off before `</think>`, it has no answer and counts as wrong, even if its reasoning contains a box. A trace of a prompt variant (§6.2) has no reasoning: the prompt closed its think block, so its whole output is graded, cut off or not, unless it has a `</think>` of its own.

**Which answer.** The last complete `\boxed{}`. Without one, the last "the answer is X" or "Answer: X" (`stated`). Without either, for math and only if the trace ended with EOS, the answer in the last sentence (`concluded`): its last math or bold span, or its only number. Boxes joined only by a comma, "and", or "or" are one answer (`\boxed{1} and \boxed{-2}` is read as "1, -2").

**What counts as correct.**
- Math: math-verify, on the answer and the gold answer. We correct what it misreads: a currency sign, a final full stop, or a thin space between thousands is removed; plain words after a number ("18 dollars") are a unit; "5 million" is 5,000,000; and two different number bases are a mismatch. As math-verify does, 10% equals both 10 and 0.1, and an answer without its base or degree sign is accepted. It is also lenient about brackets: (1,2) equals {1,2}. A column vector equals the same coordinates in parentheses, in the same order; a matrix named by a symbol (`-I`) does not equal the matrix written out.
- GPQA-Diamond: the letter, alone or followed by its text or a reason, or the exact text of one choice.
- If math-verify fails or times out, the answer counts as wrong, `grading_error` holds the reason, and the summary counts such cases.

**Metrics.** `pass_at_1` is the share of correct traces per seed, averaged over seeds. An overthinking error is defined in [4] as a wrong answer from a trace whose reasoning reached the correct solution at some point. That paper has GPT-5 judge each wrong trace. We use two string tests instead (a deviation), so our rates are not directly comparable to the paper's:
- `overthinking_stated`: the reasoning gives the gold answer in `\boxed{}` or in "the answer is X". This is strict: models often reach an answer without these words.
- `overthinking_mentioned`: the gold answer occurs anywhere in the reasoning, in a common spelling. This is loose: a short answer, or one named in the question, can occur by chance. It is null for GPQA-Diamond, where the question itself lists every choice.

**Check by hand.** `python -m edgeexit.eval.reference` samples answers with Hugging Face and records our grades. With `--skip-thinking` it closes the think block at once, so that every query gets a short answer; the token limit of a short check otherwise cuts most queries off. `tests/eval/data/hf_answers.jsonl` keeps the ends of such answers with verdicts made by reading them, and a test compares the grader with those verdicts. For GPQA-Diamond it keeps only the answer line, because the authors ask that questions are not posted.

### 6.11 Accuracy comparison

`python -m edgeexit.analysis.accuracy` (#21) compares grading runs (§6.10) of one model and benchmark, one per precision, with the published numbers in `configs/baselines.yaml`. The runs must share the run spec, sampling settings, queries, and seeds. It writes a new run directory `data/accuracy/<run-id>/`, with no `manifest.json` (as for perplexity, §4.2): `table.md` and `results.json`, which pins its inputs by SHA-256. Per precision it gives:
- accuracy (pass@1) with its 95% Wilson interval over queries. Several seeds do not narrow it, because the seeds of one query are not independent;
- the mean length of the reasoning (CoT: up to `</think>`, or all of a trace cut off before it) and of the whole output. The papers do not say which one they count;
- overthinking errors (§6.10);
- tokens per second over finished batches, and GPU hours including setup and lost batches, from the logs of `python -m edgeexit.analysis.generate`. These are wall-clock times for planning, such as the rental gate (ADR-0008), not measurements (§6.7).

### 6.12 Accuracy-vs-token curves

`python -m edgeexit.analysis.curves` (#25) turns replayed decisions into curves, in this order:
1. `nanoinfer signals`, then `edgeexit-replay` with a rules file;
2. `curves requests`: the distinct exits of all configs, for one set of traces;
3. `nanoinfer answers --requests`, then `python -m edgeexit.eval.labels`: a graded answer for each exit;
4. `curves build`: one row per config.

A trace that a config stops counts with its exit answer: its correctness, and `exit_pos` plus the answer's tokens. A trace that it does not stop counts as graded in full. The inserted tokens of the exit suffix are not counted, since they are prefilled and not decoded. Probe tokens have a number of their own, `probe_tokens_mean`: the checkpoints a config read, times the mean probe tokens of a checkpoint of that trace. It is an estimate, because signals hold the cost of a whole trace and not of each checkpoint. `--point <name>=<run>` adds a grading run of other prompts over the same queries and seeds, such as NoThinking; its sampling settings must be the same, and its traces others.

It writes a new run directory `data/curves/<run-id>/`, with no `manifest.json` (as for perplexity, §4.2): `table.md`, and `results.json`, which pins its inputs by SHA-256. Each row has the config, or the name of a `--point` as `point`; `accuracy` with its 95% Wilson interval over queries; `tokens_mean`; `exits` of `traces`; `checkpoints_mean`, the checkpoints read per trace; and, against full CoT, `lost` (right answers that became wrong: false early exits) and `gained` (the reverse). It refuses decisions, exit answers, or grades of different traces, a config that does not cover them all, and an exit without a graded answer.

---

## 7. Methods

Every method is a signal extractor (in NanoInfer) plus a stopping rule (in `exitrules`), except steering methods, which are logits processors that run online and change generation. Checkpoint kinds, signal formulas, default thresholds, and reference-code status below were confirmed against each paper and its official code on 2026-12-12 (issue #3). Details, including every place where paper and code disagree, are in [`research/core-papers.md`](research/core-papers.md). Exact strings and thresholds are fixed when each method's fidelity check passes.

| Method | Signal extractor | Checkpoint kind | Probe type | Stopping rule (paper default) | Reference code | Fidelity |
|---|---|---|---|---|---|---|
| Full CoT | none | — | — | never exit | — | — |
| Budget forcing [19] | none | every token | — | exit at budget B | not used: from the paper | — |
| NoThinking [20] | prompt variant `nothinking` (§6.2) | — | — | — | not used: from the paper | — |
| Answer stability (simple) | `answer_stability@1`: IDs of a greedy boxed answer (§6.4) | every N tokens, N = 64 | P1 | k identical in a row | ours | — |
| DEER [2] | confidence of a greedy trial answer (≤ 20 tokens): mean of max-token probabilities (`deer@1` as in the code for R1-Distill, `deer_paper@1` as in the paper) | cue: before an emitted "Wait" | P1 | C > λ, λ = 0.95 | yes, MIT | 2-level |
| Dynasor-CoT [9][10] | `dynasor@1`: probe answer IDs (sampled probe, ≤ 20 tokens; §6.4) | every N tokens, N = 64 | P1 | last k answers equal, non-empty, no hesitation word (the extractor stores an empty answer for a probe with one, which breaks the run); k ∈ {2, 3, 5, 8} | yes, MIT | 2-level |
| EAT [11] | entropy of the next token after `</think>` + answer prefix, over the full vocabulary | step ("\n\n" line end) | P2 | de-biased EMA variance < δ, α ≈ 0.2, δ swept | yes, no license file | 2-level |
| EAT + BEP | entropy bounds | step | P2 (bounded) | same rule; decide from bounds, fall back if inconclusive | — | agreement with EAT |
| Linear probe [12] | 2-layer MLP (or linear) on the last-layer hidden state | step: end of a reasoning chunk (paper: keyword split + offline LLM answer extraction; online we need a token rule, a deviation) | P3 | p > Thr, Thr = 0.85–0.9 | yes, no license file | 2-level |
| LYNX [13] | 2-layer MLP on hidden states of 2–3 middle layers + last, concatenated | cue: "hmm", "wait", "alternatively" | P3 | 1 − p ≤ conformal quantile q(δ), c = 1 − δ swept over {0.70 … 0.97} | yes, no license file | 2-level |
| ROM [14] | stateful streaming detector on one late layer (83–90% depth) | every token; exit backtraces to the previous newline or sentence boundary | P3 | first p > 0.5 | yes, MIT (code and training data; no released heads) | 2-level, with heads we train |
| TERMINATOR [16], BLADE [15], DTSR [17] | per paper | per paper | per paper | per paper | none found | optional; only if time |
| NoWait [18] | — (steering) | every token | — | — | none found | outcome only |
| Logit penalty [4] | — (steering): subtract λ from the logits of 50 overthinking-marker tokens | every token | — | — | none found (token list in paper) | outcome only |

**The simple baselines** (#25) sweep `configs/sweeps/baselines.json`. All of them exit with suffix 0, which only ends the think block, so that they differ in where they stop and not in how they answer. Deviations from the papers:
- Budget forcing: only the upper limit of [19]. We do not suppress `</think>` to force longer reasoning, which would change the main sequence, and our models are not fine-tuned for budgets.
- NoThinking: the think block of [20], closed at once, with one sample per query and seed. The paper also limits its tokens by budget forcing and samples many answers in parallel; we give it one point, not a curve. Its answers are sampled with the main settings and limit, as in the paper, while exit answers are greedy and have the `exit_answer` limit.
- Answer stability is no published method. It is Dynasor-CoT made simpler: greedy probes, and no check for hesitation words. Its answers are compared as token IDs, so two spellings of one value (`14/3` and `\frac{14}{3}`), or the same one with a space in front, count as different.

**DEER** (#27) is reimplemented from the paper and the reference code (`vllm-deer.py`, the script for R1-Distill); only its strings are copied. The two differ, so there are two extractors (§6.4). Which one the matrix uses is chosen on the dev split.
- Mean: the code's default for R1-Distill is the arithmetic mean (`--policy avg1`). The paper defines the geometric mean (Eq. 4) and recommends it.
- Cues: the code stops checking after 10 cues (`--max_judge_steps`), and the model then reasons to its end. The paper's Algorithm 1 has no such limit and does not mention one.
- Trial answer: ours is greedy, as in the paper and in the repository's HF script. `vllm-deer.py` has its temperature commented out there, so it samples at vLLM's default, temperature 1. This is a deviation from the script; the fidelity check reports what it changes.
- Inserted string: the inducer is tokenized on its own (ADR-0006), while the script tokenizes it together with the text before it. A cue mostly follows a `"\n\n"`, which then merges with the inducer's first `"\n"`, so the token IDs usually differ; the outcome level includes this. Where the cue's token starts with a space, the script keeps that space before the inducer, and ours does not.
- Main sequence: unchanged, so DEER is a pure stopping rule. The script goes on from `Wait` even where the model wrote a longer token.
- Thinking limit: the script also ends the reasoning at `--think_ratio` of the token limit. That is a budget, and is off on both sides of the fidelity check.
- The Qwen3 script differs: it stops a trial answer at `</think>`, gives 0 to one that does not reach it, and takes the geometric mean. That variant is not implemented; `deer@1` is the code's method for R1-Distill models only.

**Dynasor-CoT** (#28) is reimplemented from the reference code (`dynasor/core/cot.py`); only its strings are copied. Where the code and the paper differ, or ours differs from the code:
- Rule: the code's, k equal answers in a row. The paper instead asks for a large enough share of the last w answers, and leaves out those with a hesitation word; that variant is not implemented.
- Comparison: answers are equal as token IDs (ADR-0006). The code's `math_equal()` is looser: it ignores case, takes equal mathematics for equal (`14/3` and `\dfrac{14}{3}` differ for us), and numbers also if they differ by a factor of 100 or by a relative 1e-4. So we can exit later than the code, and the fidelity check reports how often the two disagree.
- Inserted string: the probe prompt is tokenized on its own (ADR-0006), while the code tokenizes it together with the text before it, so the token IDs can differ. The outcome level includes this.
- Main sequence: sampled with the model card's settings (temperature 0.6), where the code's default temperature is 0.7.
- Exit position: ours is the checkpoint itself, as in the paper. The code sends each probe together with the request for the next 64 tokens, and so exits 64 tokens after the probe that decided it.
- First checkpoint: ours is after 64 tokens. The code also probes before the first token.
- Exit answer: the model writes it after the exit suffix, as for every method. The code prints the answer that the probes agree on, and generates nothing.
- Cost: our probe stops at a hesitation word, where the code decodes all 20 tokens. No decision depends on the tokens after it.
- Interval: 64 tokens, as at every effort level of the code but the most aggressive one (32).
- The code's servers (`dynasor/cli/vllm_server.py`, `sglang_server.py`) decide in a function, `should_early_exit()`, that ends in `return True`. Read literally, they exit at the first probe without a hesitation word once there are k, whether or not the answers agree. We follow `cot.py`, which does compare them.

**EAT** (#26) is reimplemented from the paper and the reference code, none of it copied. Where the paper is silent or the two differ:
- Temperature and unit: the paper gives neither. The entropy is that of the distribution at temperature 0.6, in bits, as in the code, which reads the scores that sampling at 0.6 has already divided. Both set the scale of δ.
- Inserted string: `"\n</think>\nFinal answer: "`, the code's. The code puts it after the line without the `"\n\n"` that ends it, and the paper's equations put `</think>` right after that `"\n\n"`. The engine cannot take back half a token, so ours follows the `"\n\n"`: the model sees two newlines more than in the code, and one more than in the paper. This is a deviation.
- Checkpoints: none after the last line, which no `"\n\n"` ends; an exit there would save nothing.
- Rule: both the paper's and the code's are settings of `ema_variance` (§6.5). Which one the matrix uses, and δ, are chosen on the dev split.
- Token limit: the paper stops every trace at 10,000 tokens. We do not, in either side of the fidelity check.

"No license file" means the authors granted no license. Copying or vendoring such code needs the author's decision (AGENTS.md, "Ask the author first"). Running it from its own checkout in `edgeexit/fidelity/` copies nothing into this repository.

Thresholds are tuned on a held-out dev split, never on the test set (`RESEARCH_PLAN.md` §8.5). Each method's module docstring cites the paper (title, authors, arXiv ID) and states whether it was reimplemented from code or from the paper.

---

## 8. Fidelity check

Every method with public reference code passes both levels on R1-Distill-Qwen-1.5B at BF16 before it is used in the matrix:

1. **Signal level.** The reference code and NanoInfer receive identical prefixes (identical token IDs, at least 30 prefixes from MATH-500), and the signal values must agree within a BF16 tolerance stated per signal.
2. **Outcome level.** On 100 MATH-500 queries, token reduction must agree within 5 percentage points, and accuracy must fall within the bootstrap 95% CI of the reference.

**EAT** (`python -m edgeexit.fidelity.eat`, #26; passed, see the result below). `--code` names a checkout of xidulu/EAT at 93a46f7, which the tool verifies. Its entropy and exit functions are called as they are; the module's docstring lists what differs around them.
- Signal level: 60 prefixes, two from each of the first 30 MATH-500 traces, of at most 4,096 tokens. NanoInfer's value is compared with the reference's in FP32. The tolerance follows §6.8: the largest and the mean error are each at most 4 times those of the reference in BF16.
- Outcome level: both sides decide on the same 100 stored traces with the code's rule, α = 0.2, and the seven δ of `configs/sweeps/eat_fidelity.json`. The reference decides from its own signal, with its own strings and tokenization, so this level includes every deviation of §7. It drops single newlines from the first and the last line, which ours keeps. Reduction counts reasoning tokens. NanoInfer generates the exit answers of both sides, with exit suffix 0, so that only the exits differ; the paper samples 128 answers per exit instead. Every δ must pass.
- Steps: `nanoinfer signals` with `eat@1`; `reference`, into a new run directory `data/fidelity/eat/<run-id>/` with `results.json`, `reference.jsonl`, and `prefixes.jsonl`; `edgeexit-replay` with the sweep; `requests`, `nanoinfer answers`, and `edgeexit.eval.labels`; then `report`, which adds `report.json`. `report` refuses other traces, fewer than 100 of them, and another sweep.
- Result (run `eat-20270102-001838-bd81220`, `report.json`; labels `labels-20270102-091108-bd81220`): **passed**. Signal level: the largest error is 0.096 bits (tolerance 0.441) and the mean error 0.020 bits (tolerance 0.107). Outcome level, in percent over the same 100 traces:

  | δ | reduction, reference | reduction, ours | accuracy, reference [95% CI] | accuracy, ours |
  |---|---|---|---|---|
  | 1 | 75.7 | 75.1 | 81 [73, 88] | 77 |
  | 2^-2 | 75.2 | 74.6 | 80 [72, 88] | 76 |
  | 2^-4 | 72.9 | 72.5 | 78 [70, 86] | 78 |
  | 2^-6 | 63.8 | 63.5 | 80 [72, 88] | 80 |
  | 2^-8 | 49.8 | 51.1 | 82 [74, 89] | 83 |
  | 2^-10 | 30.1 | 30.0 | 85 [78, 92] | 85 |
  | 2^-12 | 25.4 | 25.7 | 82 [74, 89] | 84 |

**DEER** (`python -m edgeexit.fidelity.deer`, #27; passed, see the result below). `--code` names a checkout of iie-ycx/DEER at c9dd19f, which the tool verifies. Its confidence function is called as it is; the module's docstring lists what differs around it.
- Signal level: up to three cues from each of the first 30 MATH-500 traces, among those of `deer@1`, after at most 4,096 tokens, with identical token IDs. Both means are compared with the reference's in FP32, with the tolerance of §6.8 as for EAT. A prefix is left out if the two most likely tokens of some step of the FP32 trial answer are closer than 0.5 in log probability: there, rounding alone can change the answer. So is one where the reference's own BF16 and FP32 answers differ, whose gap would widen the tolerance. At least 30 must remain, which `reference` checks before its long pass.
- Outcome level: both sides decide on the same 100 stored traces, with the three λ of `configs/sweeps/deer_fidelity.json` for each extractor: `deer@1` against the script's defaults, and `deer_paper@1` against its options for the geometric mean and no limit on cues. The reference decides from its own greedy trial answers, with its own text and tokenization. NanoInfer generates the exit answers of both sides, with exit suffix 0. Every config must pass.
- `as_scripted` in the report gives the same rows against the trial answers that `vllm-deer.py` samples at temperature 1 (§7), with one seed. They are no part of what must pass.
- Steps: those of EAT, with `deer@1,deer_paper@1`, and a run directory under `data/fidelity/deer/`.
- Result (run `deer-20270102-110400-e4b0fff`, `report.json`; labels `labels-20270102-124128-e4b0fff`): **passed**. Signal level, in probability, on the 56 prefixes that remain of 78: for `deer@1` the largest error is 0.013 (tolerance 0.083) and the mean error 0.0013 (tolerance 0.0061); for `deer_paper@1` they are 0.014 (tolerance 0.084) and 0.0015 (tolerance 0.0064). Outcome level, in percent over the same 100 traces; the last column is the reduction of the reference as scripted, with sampled trial answers:

  | extractor | λ | reduction, reference | reduction, ours | accuracy, reference [95% CI] | accuracy, ours | reduction, as scripted |
  |---|---|---|---|---|---|---|
  | `deer@1` | 0.9 | 46.6 | 49.7 | 80 [72, 88] | 80 | 48.3 |
  | `deer@1` | 0.95 | 44.8 | 45.2 | 79 [71, 87] | 81 | 42.3 |
  | `deer@1` | 0.97 | 41.6 | 41.0 | 83 [75, 90] | 83 | 40.9 |
  | `deer_paper@1` | 0.9 | 64.5 | 66.2 | 79 [71, 87] | 80 | 62.7 |
  | `deer_paper@1` | 0.95 | 58.7 | 59.2 | 83 [75, 90] | 83 | 53.2 |
  | `deer_paper@1` | 0.97 | 53.2 | 53.0 | 84 [76, 91] | 83 | 52.3 |

  Against the script's sampling, one config is outside the 5 points: `deer_paper@1` at λ = 0.95, by 6.0; the other five are within both limits. On the whole traces, both sides have the same 2,806 cues, and our geometric mean differs from the reference's by 0.019 on average, where the text before the inducer is tokenized together with it (§7).

**Dynasor-CoT** (`python -m edgeexit.fidelity.dynasor`, #28; passed, see the result below). `--code` names a checkout of hao-ai-lab/Dynasor at 0d2f1b9, which the tool verifies. The loop of `dynasor/core/cot.py` runs as it is, with a client that plays back a stored trace and answers its probes; the module's docstring lists what differs around it.
- Random numbers: the reference's probes draw those of our sampler for the same checkpoint (§4.3), so the two sides differ by their methods and not by luck.
- Signal level: three checkpoints from each of the first 30 MATH-500 traces, after at most 4,096 tokens, with identical token IDs: two with a usable answer on our side and one without, where there are such. An answer has no distance, so the tolerance is in which prefixes count. One is left out if some token of the FP32 probe changes when its random number and top-p each move by 0.02, or if the reference's own BF16 and FP32 probes differ: there, rounding alone can change the answer. On the others, at least 30 and at least 15 of them with a usable answer of the reference's, every answer must equal the reference's in FP32 as text, without the spaces around it.
- Outcome level: both sides decide on the same 100 stored traces with k = 2, 3, 5, and 8 (`configs/sweeps/dynasor_fidelity.json`). The reference decides from its own probes, text, and tokenization, and exits 64 tokens after the probe that decides (§7), so this level includes the deviations in rule timing, first checkpoint, and comparison. NanoInfer generates the exit answers of both sides, with the exit suffix `dynasor`. Every k must pass. The report also gives the reference's reduction without the lag, and how many of the answers it prints itself are correct.
- Answer comparison (ADR-0006): on our own answers, over the checkpoints whose last k are all usable, how often token IDs, text, and the code's `eqaul_group()` find them equal. The differences are the disagreement rates.
- Steps: those of EAT, with `dynasor@1`, and a run directory under `data/fidelity/dynasor/`.
- Result (run `dynasor-20270102-193158-1cb0730`, `report.json`; labels `labels-20270103-003822-410ed9e`): **passed**. Signal level: on the 43 prefixes that remain of 78, 36 of them with an answer, all 43 answers are the reference's. Outcome level, in percent over the same 100 traces; "without lag" is the reference's reduction if it exited at the probe that decides, as ours does:

  | k | reduction, reference | reduction, ours | accuracy, reference [95% CI] | accuracy, ours | reduction, reference without lag |
  |---|---|---|---|---|---|
  | 2 | 45.6 | 45.2 | 84 [76, 91] | 84 | 46.5 |
  | 3 | 31.2 | 31.0 | 84 [77, 91] | 84 | 31.9 |
  | 5 | 19.0 | 18.6 | 85 [78, 92] | 85 | 19.5 |
  | 8 | 14.5 | 14.9 | 85 [78, 92] | 85 | 14.7 |

  For every k, as many of the answers that the script prints itself are correct as of those that the model writes after the same exits. On the whole traces, 7,170 of 7,493 answers (95.7%) have the reference's text, where it tokenizes the trace's text itself (§7).

  Answer comparison, on the runs of k usable answers in a row; the last two columns are the disagreement rates, in percent of the runs:

  | k | runs | equal as token IDs | equal as text | equal for the script | IDs against text | IDs against the script |
  |---|---|---|---|---|---|---|
  | 2 | 1,479 | 1,060 | 1,060 | 1,119 | 0.0 | 4.0 |
  | 3 | 1,128 | 746 | 746 | 791 | 0.0 | 4.0 |
  | 5 | 790 | 475 | 475 | 498 | 0.0 | 2.9 |
  | 8 | 572 | 307 | 307 | 317 | 0.0 | 1.7 |

Methods without reference code are marked "reimplemented from paper", with every interpretation listed in the appendix. The reference code runs only in the Python tier (`edgeexit/fidelity/`).

---

## 9. Mandatory tests

| ID | Test | Gate |
|---|---|---|
| T1 | Each kernel matches golden files within its tolerance (golden files made by `edgeexit.oracle` from HF/PyTorch) | Merge |
| T2 | Full-model logits for fixed prompts match HF golden files within tolerance, per model and precision | N1 / N3 |
| T3 | Bitwise identity of logits, and of sampled tokens on the main sequence and on side branches, at batch 1 vs batch 4 on the same device (see below) | N2 |
| T4 | Bitwise identity between the RTX 4050 and a trace GPU (hash of logits for fixed sequences) | Before using any trace-GPU output |
| T5 | Online exit decisions equal `edgeexit-replay` decisions on 100% of a ≥ 50-query × 2-config subset | B4 |
| T6 | Run-spec IDs equal the IDs from HF tokenizer + chat template (`python -m edgeexit.runspec check`) | Merge |
| T7 | `exitrules` unit tests on synthetic signal sequences | Merge |
| T8 | BEP soundness: whenever BEP decides without fallback, the decision equals the full-head decision (including FP16/FP32 accumulation error) | B8 |
| T9 | Energy measurement repeatability: run-to-run variation < ~5% on a fixed workload (target; see below) | B6 |

**T2 in practice** (#8, #16–#19). `ModelGolden.T2LogitsAndHiddenStatesWithinTolerance` runs each main-matrix model at each precision of §4.2 against its golden set, over three prompts. It skips a model whose golden set or weights are not on disk, so check that it ran. Tests look in `data/`, or in `EDGEEXIT_DATA_DIR` if it is set.

**T3 in practice** (#11, #14).
- Unit tests, label `gpu`:
  - `ModelGolden.RowsOfSeveralSequencesGiveTheBitsEachGivesAlone`: on the real weights of every main-matrix model at BF16, W4-AWQ, W4-GPTQ (#16), W3 (#17), and FP8 (#18), one forward pass over four main sequences at different positions and a side branch, in either row order, and with one sequence leaving early. Every row's logits must be bitwise equal to that sequence's logits alone.
  - `DecodeBatch.*`: on a tiny random model, each slot of a static batch gets its tokens, logprobs, and logit hashes alone, with mixed prompt lengths, sampling settings, early EOS, and groupings.
  - `Generate.ABatchWritesWhatBatchOneWritesWithOrWithoutCudaGraphs`: `--batch 1`, `2`, and `4`, with CUDA graphs, and `--batch 1` and `4` without, write the same `traces.jsonl` and `logit_hashes.jsonl` bytes.
  - `Generate.RunsAQuantizedModelWithTheSameTracesAtEveryBatchSize`: the same for W4-AWQ, W4-GPTQ, W3, and FP8, over five queries at `--batch 1`, `3`, and `4`.
  - `Generate.ResumesAnInterruptedRunWithoutChangingItsTraces`: a run interrupted after its first query and resumed at another batch size writes the bytes of an uninterrupted run.
  - `CudaGraphs.*`: on a tiny random model, graphs give the bits of direct launches for decode steps with changing static-batch rows, a side branch, both length buckets, and a second KV cache.
- On the real model, run `nanoinfer generate --seed <n> --logit-hashes` over the same queries at `--batch 1`, `--batch 4`, and `--batch 3` (so each query has different neighbours), and compare the three `traces.jsonl` files, and the three `logit_hashes.jsonl` files, byte for byte with `cmp`. Equal files mean equal tokens, logprobs, and logit hashes at every generated position. The manifests differ only in `created_at`.
- `logit_hashes` cover every generated position, the first token's included (from the last prompt row's logits). Prompt positions are not hashed, but every generated position's logits depend on them through the KV cache.
- On the 6 GB measurement GPU, the KV cache for 4 × (prompt + 32768) tokens does not fit beside the BF16 weights, and `nanoinfer generate` refuses it before loading anything. A batch-4 run therefore needs a smaller `--max-new-tokens`, the same in all three runs; the memory check names the sizes, so try a limit and lower it until it is accepted.
- CUDA graphs are on by default (#12), so the procedure above tests them. To check that graphs change no bit, also compare a `--no-cuda-graphs` run with a graph run.
- Side branches (#24), label `gpu`:
  - `ModelGolden.SampledSideBranchesGetTheSameTokensAtBatchOneAndFour`: on the real weights of every main-matrix model at every precision, the sampled tokens and logprobs of four side branches decoded together are those of each decoded alone.
  - `SideBranches.GetTheTokensOfAnOrdinarySequenceAtEveryBatchSize`: on a tiny random model, greedy and sampled branches at batch 1, 4, 7, and 16 give the tokens and logprobs of the same tokens in a main sequence.
  - `Signals.ASecondPassGivesTheSameBytesAtEveryBatchWithOrWithoutCudaGraphs`, and the same for `Answers`: the files are the same bytes.
- On the real model, run `nanoinfer answers --step-stride <n>` over the same traces at two values of `--batch`, and compare the two `answers.jsonl` files with `cmp`; likewise two passes of `nanoinfer signals`.

**T9 in practice** (#13).
- Unit tests:
  - `PhaseTimer.*`, `Nvml.*`, `QueryMeter.*`, and `Generate.MeasuresEachQueryAtBatchOneAndChangesNoOutputBit`, label `gpu`;
  - `MeasurementJson.*` (C++) and `tests/analysis/` (Python), against the shared fixture (§6.7).
- On the measurement GPU, run one fixed workload at least 3 times, each into its own directory: the same run spec, queries, seed, and token limit, `--batch 1 --measure`. Then run `uv run python -m edgeexit.analysis.t9 <dir> <dir> <dir> --out <file>`.
  - It refuses runs whose queries or token counts differ.
  - For each run it totals the energy, the energy above idle, the GPU time, and the wall-clock time over the queries, and reports their spread across runs, (max − min) / median.
  - It passes if the spread of the total energy is below 5%.
- The author sets the conditions of §11 (power, power mode, clock locking) before the runs. The code changes none of them.

---

## 10. Milestones and gates

| By | Milestone | Done when |
|---|---|---|
| 2026-12-27 | **N1**: safetensors loader, Qwen2 BF16 forward, greedy decode | T1, T2 on R1-Distill-Qwen-1.5B |
| 2027-01-12 | **N2**: static KV cache, Philox sampler, CUDA graphs, static batch, CUDA events, NVML | T3 |
| 2027-01-31 | **N3**: W4-AWQ/GPTQ, W3, FP8 kernels; Qwen3 graph; first BF16 and W4 traces (= B1–B2) | MATH-500 accuracy close to published numbers [3][4] |
| 2027-02-28 | B3–B6: methods, signal pass, replay, T5, energy module, pilot, rental-gate evaluation | Table 1 v1 on one model |
| 2027-03-31 | B7: full matrix | Tables 1 and 2; **Part G go/no-go** |
| 2027-04-30 | B8–B10: BEP (PyTorch, then fused kernel), end-to-end online runs | Table 3 |
| 2027-05-20 | Ablations, writing | Complete draft |
| ~2027-05-28 | ARR submission | — |

**Fallback (decided 2026-12-10):** if N3 is not done by 2027-01-31, Part G shrinks to an LM-head overhead analysis (no new method), the Nemotron-Nano-4B extension subset is cut, and the target stays EMNLP 2027 (Findings acceptable).

**Rental gate (ADR-0008):** the evidence goes in `docs/gates/rental.md`. Rent only after the author approves, within the $30 cap.

---

## 11. Measurement protocol

The full protocol is in `RESEARCH_PLAN.md` §6.5. The facts below were verified on the measurement GPU on 2026-12-10:
- `nvmlDeviceGetTotalEnergyConsumption` works on the RTX 4050 Laptop GPU (driver 580.196.07). Energy is the counter difference per query, not integrated power samples.
- RAPL exists but needs root. CPU energy is reported only if access is granted; otherwise the paper states it is excluded.
- Clock locking (`nvidia-smi -lgc`) needs root and is applied by the author, not by agents. NanoInfer only reads through NVML (§6.7).
- Conditions: plugged in, fixed power mode, ≥ 3 interleaved repetitions per configuration, median with CI, temperature logged, idle baseline measured and reported alongside totals.

---

## 12. Open items

- Label stride for §6.6, set from the pilot's measured cost. `nanoinfer answers` logs its tokens and time.
- Step boundaries that two tokens spell together (§6.2, §6.4): the engine cannot see them. Finding them needs a new run-spec field (the tokens that end, and those that start, with a newline), and then `--spec` (§5) to use the new run spec with stored traces.
- The exact checkpoint definitions and default thresholds for each method, fixed when its fidelity check passes. Paper/code disagreements to settle there are listed in `docs/research/core-papers.md` (for example DEER's confidence mean, EAT's prefix string and de-biasing).
- The linear probe [12] needs an online chunk rule (paragraph boundary followed by a keyword) and an exit answer in place of the paper's LLM-extracted intermediate answer. Both are deviations to record.
- Hidden states for LYNX are needed at several layers per cue, so `hidden/<layer>` must cover each probed layer (§6.4).
- Which reasoning-mode prompt and sampling settings to use for each model (taken from each model card and recorded in `configs/`).
- License review for publishing traces of each model.
