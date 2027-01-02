# Core papers: method details for reimplementation

Reading notes for issue #3. Each method section records where checkpoints go, the signal formula, the default thresholds, and whether official code exists. These notes feed [`docs/SPEC.md`](../SPEC.md) §7 and §12.

- **Checked on:** 2026-12-12.
- **Versions read:** the arXiv version listed under each heading (the latest on that date), plus the official repository at its default branch on that date.
- Descriptions are paraphrased. Short strings such as prompt suffixes are quoted exactly, because a reimplementation must reproduce them token for token.
- "Paper" and "code" are kept apart on purpose. Where they disagree, both are recorded; the fidelity check (SPEC §8) decides which one we follow, and the choice is logged as a deviation.

Citation numbers [n] refer to `docs/RESEARCH_PLAN.md` §15. Bibliographic checks are in [`citation-audit.md`](citation-audit.md).

---

## Summary table

| Method | Checkpoint kind | Signal | Default rule | Official code | License |
|---|---|---|---|---|---|
| DEER [2] | cue: before an emitted "Wait" | confidence of a greedy trial answer (mean of max-token probabilities) | exit if C > 0.95 | [iie-ycx/DEER](https://github.com/iie-ycx/DEER) | MIT |
| Dynasor-CoT [9][10] | every N = 64 tokens | trial answer from a sampled probe | exit if the last k probe answers agree, are non-empty, and contain no hesitation word | [hao-ai-lab/Dynasor](https://github.com/hao-ai-lab/Dynasor) | MIT |
| EAT [11] | step: each "\n\n" line end | entropy of the next token after appending `</think>` (+ prefix) | exit if de-biased EMA variance < δ (swept) | [xidulu/EAT](https://github.com/xidulu/EAT) | no license file |
| Linear probe (Zhang et al.) [12] | end of a reasoning chunk that holds an intermediate answer | MLP classifier on the last-layer hidden state at the chunk's last token | exit if p > Thr (0.85 to 0.9 in the paper) | [AngelaZZZ-611/reasoning_models_probing](https://github.com/AngelaZZZ-611/reasoning_models_probing) | no license file |
| LYNX [13] | cue: "hmm", "wait", "alternatively" | MLP on concatenated hidden states of a few layers at the cue token | exit if 1 − p ≤ conformal quantile q(δ), c = 1 − δ swept over {0.70, 0.80, 0.90, 0.95, 0.97} | [farukakgul/LYNX](https://github.com/farukakgul/LYNX) | no license file |
| ROM [14] | every token (trigger), then backtrace to the previous newline or sentence boundary | streaming detector (attention projector + recurrent cell + linear head) on one late layer | trigger at first p > 0.5 | [SaFo-Lab/ROM](https://github.com/SaFo-Lab/ROM) | MIT |
| Logit penalty [4] | every token (steering) | none; subtract λ from the logits of 50 "overthinking marker" tokens (the paper's term) | λ swept in {0.5 … 4.0} | none found; token list in paper Table 8 | — |

No official code was found for TERMINATOR [16], BLADE [15], DTSR [17], or NoWait [18]: none of their papers links a repository, and a GitHub search on 2026-12-12 found nothing. SPEC §7 previously listed NoWait as "yes"; that is corrected.

---

## Simple baselines: budget forcing [19] and NoThinking [20]

Read on 2026-12-31 for issue #25.

**Budget forcing** (s1, arXiv:2501.19393, §3). An upper limit on thinking tokens is enforced by appending the end-of-thinking delimiter, optionally followed by "Final Answer:", so that the model answers at once. A lower limit is enforced by suppressing the delimiter and optionally appending "Wait". We use the upper limit only, without "Final Answer:".

**NoThinking** (arXiv:2504.09858, §3.1; W. Ma, J. He, C. Snell, T. Griggs, S. Min, M. Zaharia). The think block is prefilled with one sentence, "Okay, I think I have finished thinking.", and closed, and the model writes its solution after it. The examples in the paper's appendix show slightly different sentences ("Okay, I have finished thinking."); we use the one of §3.1. Tokens are limited by budget forcing with "Final Answer:". The main model is R1-Distill-Qwen-32B, far larger than ours.

## DEER: Dynamic Early Exit in Reasoning Models [2]

arXiv:2504.15895v3 (2025-09-28). ICLR 2026 poster (OpenReview). Code: iie-ycx/DEER (MIT).

**Checkpoint.** An *action transition point*. The recommended monitor is a linguistic cue: whenever the model is about to emit "Wait", generation pauses before the cue. In the code the main generation uses "Wait" as a stop string, so the checkpoint prefix excludes the cue token. If the model does not exit, "Wait" is appended back and reasoning resumes, so the main sequence is unchanged; this makes DEER a pure stopping rule. Alternatives in the paper: "Alternatively" as the cue, or an entropy monitor that marks a "\n\n" step whose first-token entropy exceeds 0.672.

**Signal.** At a checkpoint the model gets an answer-inducing suffix and greedily decodes a short trial answer inside `\boxed{…}`. Confidence C is the mean of the per-token maximum probabilities of the trial-answer tokens.
- Paper (Eq. 4): geometric mean.
- Code: `--policy` selects `min`, `avg1` (arithmetic mean), or `avg2` (geometric mean). The defaults differ by script: `vllm-deer.py` (R1-Distill) defaults to `avg1`, and `vllm-deer-qwen3.py` defaults to `avg2`. The README uses `avg1` for R1-Distill-14B and `avg2` for Qwen3-4B.
- The paper compares both means (Table 7), finds that the arithmetic one exits too early, and recommends the geometric one.
- Code: the mean skips the first generated token and covers the rest up to and with the token that completes a stop string (`}` followed by a newline, `.`, `\` or `}`, or preceded by a space or `)`; a bare `}` does not stop). The trial answer is capped at 20 tokens (`--prob_check_max_tokens`).
- Code: `vllm-deer.py` leaves the temperature of the trial answer commented out, so vLLM samples it at temperature 1, and the confidence uses the sampled tokens' probabilities. The paper and `vanilla_deer.py` decode greedily.
- Code: only the first 10 cues are checked (`--max_judge_steps`); the paper does not mention a limit.
- Code for Qwen3: the trial answer stops at `</think>`, and its confidence is 0 if it does not get there.

**Strings.**
- Inducer, vLLM code: `"\n**Final Answer**\n\\boxed"`. For GPQA: `"\n**Final Answer**\nI believe the final answer, rather than the option, is \\boxed"`.
- Inducer, `vanilla_deer.py` (HF version): `"\n**Final Answer**\n\nThe final answer is \\boxed"`.
- Paper appendix: the same idea, printed without the Markdown bold.
- Exit suffix (code): `"\n</think>\n\n"`, then the exit answer is generated.

**Defaults.** λ = 0.95 for all datasets; the paper reports robustness for λ in about 0.9 to 0.97. Greedy decoding, max length 16,384 in the paper. The code also forces the end of thinking at `max_len × think_ratio` (default 0.9; README examples use 0.6 for R1-Distill-14B and 0.8 for Qwen3-4B). DEER-Pro averages over N = 4 inducer prompts with α = 1.

**Notes for us.**
- Probe type P1. Cost per checkpoint: prefill the inducer suffix plus up to 20 decoded tokens, on a KV fork.
- The paper itself names probe latency as a cost and proposes branch-parallel decoding to hide it. That supports measuring ρ.
- `avg1` and `avg2` are two extractors, and both go through the fidelity check (SPEC §7, §8).
- The `think_ratio` cutoff is a budget rule layered on DEER; replay must model it separately, or disable it in both implementations.

## Dynasor-CoT / Certaindex [9][10]

Dynasor-CoT: ICLR 2025 Workshop FM-Wild (ML Anthology, OpenReview). Certaindex: arXiv:2412.20993v2 (2025-05-27), NeurIPS 2025 poster (OpenReview). Code: hao-ai-lab/Dynasor (MIT).

**Checkpoint.** Every fixed token interval. The paper's example is 64 tokens, and it sweeps T ∈ {32, 64, 128, 256, 320}. The code's effort levels use chunk size 64 (32 for the most aggressive level).

**Signal.** A probe appends an answer-extraction suffix to the current prefix and decodes a short answer. The probe tokens are discarded before the main decoding resumes, so the main trace is unchanged (pure stopping rule).
- Paper suffix: "Oh, I suddenly got the answer to the whole problem. Final Answer: boxed{". The paper says the exact wording is not critical.
- Code suffix: `"... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{"`.
- Code probe decoding: **sampled**, temperature 0.6, top-p 0.95, at most 20 tokens. The answer is the text up to the first unmatched `}`.

**Rule.**
- Paper: certainty C_k is the fraction of the last w probe answers equal to the current one; exit when C_k ≥ τ. Probe answers that contain hesitation words ("wait", "hmm") are marked uncertain and left out of the check.
- Code: exit when the last k answers are all equal (string or math equivalence via `eqaul_group`), all non-empty, and none of the k probe responses contains a word from `["wait", "hold", "but", "okay", "no", "hmm"]`. Effort levels set (k, chunk): mild (8, 64), low (5, 64), mid (3, 64), high (2, 64), crazy (2, 32).
- Code exit suffix: `"\n\n...</think>\n Oh, I have got the answer to the whole problem\n**Final Answer:**\n\\[\n \\boxed{"` followed by the agreed answer.

**Notes for us.**
- Probe type P1, about 20 decoded tokens every 64 tokens. This is the most probe-heavy method in the matrix.
- Probes are *sampled*. Resolved by ADR-0009 (2026-12-12): the sampler key includes a branch ID derived from the fork position, so probes are sampled as in the reference code and stay replay-exact.
- The hesitation-word check is a substring test on decoded text. Since #28 the engine makes the same test with a table over token IDs (SPEC §6.2, `stop_strings`), so there is no disagreement to report; only the answer comparison has one.
- Code (`dynasor/core/cot.py`, read for #28): the probe after p tokens is sent together with the request for tokens p to p + 64, and is read after them. So the code probes at 0, 64, 128, ..., and exits 64 tokens after the probe that decided it.
- Code: the servers (`dynasor/cli/vllm_server.py`, `sglang_server.py`) do not compare the answers: `should_early_exit()` in `dynasor/core/entropy.py` ends in `return True` where `return False` seems meant.

## EAT: Entropy After `</think>` [11]

arXiv:2509.26522v3 (2026-04-08). No venue stated. Code: xidulu/EAT (no license file).

**Checkpoint.** Every reasoning line, meaning each time "\n\n" is generated. The paper calls this schedule a convenience and shows that other schedules (for example every 100 tokens) also work (appendix G).

**Signal.** EAT_n = entropy of the next-token distribution after appending the end-of-thinking token, and for older models a short prefix, to the current prefix. One forward pass, no decoding. The paper states that entropy is always computed over the full-vocabulary logits.
- Main text (Eq. 12): the suffix is `</think>` plus a newline. This is enough for DeepSeek-R1-0528-Qwen3-8B.
- For R1-Distill-Qwen-1.5B and R1-Distill-Llama-8B, the appendix says a prefix is needed. Eq. 13 gives `</think>\n The final answer: ` (with a trailing space). §5.2 instead says "\nFinal answer:" was used for all models.
- Code (`compute_entropy_ngram.py`): `"\n</think>\nFinal answer: "` appended to the line **without** its "\n\n" (corrected in #26; an earlier version of this note said after it). In the paper's equations r_n ends with "\n\n", and `</think>` follows at once.
- Code: the entropy is that of the distribution at **temperature 0.6**. It is computed from the `scores` of `generate(temperature=0.6)`, which Transformers has already divided by the temperature. The paper does not mention one.
- Code: of the four values it stores per line after the plain next-token entropy, the notebooks use the first, which depends on no sampled token.
- Code: entropy in **bits** (log base 2). The paper does not state the base. The base rescales δ, so record it.

**Rule (Alg. 1).** EMA mean M_n = (1 − α)M_{n−1} + α·EAT_n and EMA variance V_n = (1 − α)V_{n−1} + α(EAT_n − M_n)², starting from M_0 = V_0 = 0. De-biased V'_n = V_n / (1 − (1 − α)^n). Exit when V'_n < δ or when `</think>` is generated.
- Defaults: α ≈ 0.2. δ is swept over 2^−k for k = 0 … 39. Max reasoning budget 10K tokens.
- Code (`early_stopping_utils.py`): the EMA mean starts at the first value rather than 0, there is no de-biasing, and there is a warm-up `min_distance = 25` lines before any exit. Code and paper therefore differ in three details. The code (at 93a46f7) skips the first 25 checkpoints after the first one, so 26 in all, and returns the index of the checkpoint before the one that met the threshold.

**Notes for us.**
- Probe type P2. Cost per checkpoint: one forward over the suffix tokens plus a full-vocabulary softmax. This is the target of Part G.
- The paper's runtime check reports under 0.1 s overhead per check at 8K context. The paper's experiments ran on a cluster of 40 GB A100 GPUs.
- The official pipeline computes EAT post hoc over completed traces, which matches our signal pass (ADR-0005).
- The official code re-tokenizes concatenated strings, so token boundaries at the join ("\n\n" + "\n</think>") may merge. Our run spec must fix the suffix as token IDs (ADR-0006), and the fidelity check must compare on identical IDs.

## Linear / MLP probe (Zhang et al.) [12]

arXiv:2504.05419v1 (2025-04-07, "Preprint. Under review."). No venue found. Code: AngelaZZZ-611/reasoning_models_probing (no license file). Its README links trained classifier weights on Google Drive; the dataset is marked "coming soon".

**Checkpoint.** The end of a *reasoning chunk*.
1. Split the trace into paragraphs.
2. Start a new reasoning path at each paragraph that begins with a keyword: "wait", "double-check", "alternatively", "make sure", "another way", "verify", "to confirm" (paper Table 3).
3. Merge paragraphs of one path into a chunk.
4. An external LLM (Gemini 2.0 Flash) extracts each chunk's intermediate answer and judges it. Chunks without an answer are merged into the nearest chunk that has one.

**Signal.** The last-layer hidden state at the chunk's last token, fed to a two-layer MLP that outputs p = P(intermediate answer correct). Grid search sometimes picks a purely linear probe (hidden size 0).

**Rule.** Walk the chunks in order. Exit at the first chunk with p > Thr and take that chunk's intermediate answer as the final answer; no new answer is generated.
- Reported result: R1-Distill-Llama-8B on MATH. Thr = 0.85 matches no-exit accuracy with about 24% fewer tokens. Thr = 0.9 gives identical accuracy with about 19% fewer.
- The early-exit experiment is offline over complete traces, with a 10K generation cap.

**Notes for us.**
- Probe type P3. Cost per checkpoint: one small MLP.
- Chunk boundaries depend on an LLM judge that cannot run online. For an online checkpoint we must reimplement chunking with token rules: a paragraph boundary followed by a keyword. Taking "the intermediate answer" also needs an exit answer instead (our exit suffix). Both are deviations from the paper and must be logged.
- The paper used R1-Distill-Llama-8B and others, but not our three main models, so probes must be trained for each model and precision (this matches H2c).

## LYNX [13]

arXiv:2512.05325v1 (2025-12-05). No venue stated. Authors: Ö. F. Akgül, Y. H. Kalaycı, R. Kannan, W. Neiswanger, V. Prasanna. Code: farukakgul/LYNX (no license file).

**Checkpoint.** Cue tokens S = {"hmm", "wait", "alternatively"}. Exit is considered only at cues. Labels come from *forced exits*: the prefix up to but **not including** the cue token, plus the exit suffix `</think> Final Answer: \boxed{`, then a short greedy answer (code: 64 tokens, temperature 0).

**Signal.** The hidden states *at* the cue token from a few layers, concatenated, fed to a two-layer ReLU MLP with a sigmoid output, trained with class-weighted BCE.
- Paper: two middle layers plus the final layer.
- Code (`build_dataset_vllm_hybrid.py`) picks layers from the model's depth: 64 layers → (16, 32, 48) + last; 36 → (12, 18, 24) + last; 32 or any model id containing "nemotron" → (8, 16, 24) + last; otherwise (9, 16) + last.
- For R1-Distill-Qwen-1.5B (28 layers, SPEC §4.1) this gives (9, 16) + last. OpenReasoning-Nemotron-1.5B (also 28 layers) would match the "nemotron" string rule and get (8, 16, 24) + last. That is a quirk to resolve in fidelity, not to copy blindly.
- Note the asymmetry: the features include the cue token's own hidden state, while the exit prefix ends before the cue.

**Rule.** Split conformal prediction. On a calibration set, take nonconformity scores s = 1 − p over cues whose forced exit was correct. Set q(δ) to their (1 − δ) quantile. At test time exit when 1 − p ≤ q(δ). The user picks c = 1 − δ; the paper sweeps c ∈ {0.97, 0.95, 0.90, 0.80, 0.70}.
- Training and calibration use MATH (train split, 7 subjects) at temperature 0.6 (code README: 200 problems per subject for training, the next 200 for calibration, max 12,048 new tokens).
- Evaluation cap: 13,000 CoT tokens.

**Notes for us.**
- Probe type P3. Cost per checkpoint: an MLP on 3 or 4 concatenated hidden states. The signal pass must store those layers at cue positions (SPEC §6.4 `hidden/`).
- The classifier is trained per model, so we train our own for each model. H2c applies.

## ROM [14]

arXiv:2603.22016v4 (2026-10-29). No venue stated. Code: SaFo-Lab/ROM (MIT). Training data: Hugging Face dataset `xinyan-wang/ROM`.

**Checkpoint.** Every generated token is scored. The trigger is t* = the first token with p_t > 0.5. ROM then *backtraces* to the nearest earlier well-formed boundary (a newline or sentence end), drops the tokens after it, and appends a fixed exit suffix. **The exit position is therefore not the trigger position.**

**Signal.** A streaming detector on the hidden states of one late layer, chosen at 83 to 90% of depth (for example layer 32 on Qwen3-8B, the default in `configs/eval.yaml`).
- A single-head causal attention projector summarizes the prefix into a 1024-dimensional vector. Its KV cache costs 4 KiB per token (paper §3.5), so the per-step cost grows with prefix length.
- A gated recurrent cell with a continuous-time correction integrates evidence over tokens, initialized from pooled prompt features.
- A linear sigmoid head gives p_t.
- Size: 19 to 23M parameters (0.07 to 0.25% of the backbones tested). The plan's description "detection head on last-layer hidden states" is imprecise: the layer is late but not last, and the head is stateful.

**Exit suffix.** `"\n</think>\n\n---\n\n### Final Answer\n\n$$\n\\boxed{"` (paper appendix, and `summarization_prompt` in `configs/eval.yaml`).

**Training.** Token-level labels come from first-correct-solution boundaries in QwQ-generated MATH500 traces. GPT-4o did the labeling and the counterfactual rewrites, once, offline. The labeled traces are teacher-forced through each backbone to train a head per backbone. The labeled CSC data is released (1,533 samples), so heads for our models can be trained **without paying for GPT-4o**.

**Coverage.** Backbones in v4: Qwen3-8B, Qwen3-14B, Gemma-4-12B-it, DeepSeek-R1-Distill-Qwen-32B, DeepSeek-R1-Distill-Llama-8B. None is in our matrix. No trained heads are released. The released model wrapper is Qwen3-specific (`Qwen3WithHead`).

**Latency claims.** The paper reports 20 to 70% lower end-to-end latency and under 0.5% detector overhead per decoding step on two backbones. The repository README instead reports 46.5% lower latency with about 5% per-token overhead. Cite the paper version, and note that the two disagree.

**Notes for us.**
- Probe type P3, but per token and stateful. Its overhead grows with context, so it is not "near zero" by construction. Measure it.
- `exitrules` must support an exit position that differs from the trigger position (a backtrace to a boundary token). See `exit_positions` in SPEC §6.4.
- Fidelity: we train the head ourselves with the released data and code, then compare signals with identical head weights in both implementations. Reference-code status is "yes (code and data), no released heads".

---

## Quantized reasoning papers

### Liu et al., Quantization Hurts Reasoning? [3]
arXiv:2504.04823v2. COLM 2025 (conference banner in the PDF). Code: ruikangliu/Quantized-Reasoning-Models (MIT).
- Confirmed: W8A8 is lossless. W4A16 weight-only and KV-cache quantization are near-lossless (≤ 1% drop).
- Confirmed: quantized models with small accuracy drops do not produce longer outputs. Aggressive low-bit settings (for example W3G128, W4A4KV4) can lengthen outputs, mostly in small models.
- The paper does not discuss whether the LM head is quantized. Plan §6.3 still needs that verified against the toolchain we use.

### Lotfi et al., Quantized Reasoning Models Think They Need to Think Longer [4]
arXiv:2606.00206v1. NeurIPS 2026 oral (OpenReview).
- Confirmed numbers: up to 52% of quantized-model failures are overthinking errors. Qwen-1.5B under AWQ 3-bit on MATH-500 drops from 85.6% to 47.0% while CoT grows from 5.2K to 23.4K tokens. The logit penalty gives a 12 to 23% CoT reduction.
- Logit penalty: at every step, subtract a fixed λ > 0 from the logits of a hand-picked list S of 50 overthinking-marker tokens. All 50 tokens carry a leading space; the list is in the paper's Table 8. λ is swept over {0.5, 0.7, 1.0, 1.5, 2.0, 2.6, 3.0, 4.0}, and the best λ per configuration is reported. No extra forward passes.
- Early exit appears only in related work (DEER is cited). The paper reports no latency, energy, or hardware measurements. This confirms the plan's statement for the whole paper, not only the part read before.
- No code repository is linked, only a blog post. A reimplementation needs the token list from Table 8 mapped to each tokenizer.

### Alimaskina, Rudas et al., Extreme Low-Bit Inference in Reasoning Models [5]
arXiv:2606.02011v1. **NeurIPS 2026 Workshop ODI** ("On-Device Intelligence: Foundation Models under Real-World Constraints"), poster (OpenReview). It is **not** in the main track, as the plan currently states. Code: brain-lab-research/quantized-reasoning (no license file).
- **Appendix B re-check (plan §2.2).** The appendix *does* compare with a DEER-style detector. It swaps their repetition-based loop detector for a general uncertainty-based detector "in the style of DEER" (hesitation cues such as "Wait" or high-entropy steps) as the trigger inside their loop-rescue pipeline. On Qwen3-32B / MATH-500, accuracy is FP16 93, plain 2-bit 65, 2-bit with the DEER-style trigger 69, 2-bit with their detector 73.
  - The comparison is a single model and benchmark, accuracy only, at 2-bit, and the detector is used as a rescue trigger rather than as an early-exit method. No token, latency, or energy numbers are given for it. There is no Dynasor comparison.
  - So gap G2 still holds, but the wording "no comparison to DEER/Dynasor found" must change (see `citation-audit.md`, proposed plan edits).
- Loop detector defaults: within the last 1,024 tokens, a 20-gram appearing at least 4 times.
- End-to-end speed is derived from measured throughput (their Table 5) times token count, not measured per query. No energy numbers. This confirms the plan.

---

## Benchmarks and closest systems work

### EffiReason-Bench [6]
arXiv:2511.10201v1. Confirmed: the backbones are Qwen2.5-Instruct (7B, 14B, 32B) and Llama-Instruct (1B, 8B, 70B), with no R1-style reasoning models. Efficiency is token-based (the E3-Score combines accuracy and tokens). No latency, energy, or probe-overhead measurement.

### OckBench [7]
arXiv:2511.05722v3. Authors: Z. Du, H. Kang, S. Han, T. Krishna, L. Zhu. Confirmed: it introduces the "Overthinking Tax" and treats token count as the efficiency measure, arguing that latency and cost scale with it.

### SpecExit [8]
arXiv:2509.24248v2. Confirmed: it states that probing-based methods such as DEER pay a detection overhead that limits end-to-end latency gains (its Figure 1a). It reports 66% shorter generations and up to 2.5× lower latency than a speculative-decoding baseline. It needs a trained draft model, so it stays out of our runs (SPEC §1).

### FlashHead [31]
arXiv:2603.14591v1. Confirmed:
- The classification head is up to 60% of parameters and 50% of inference compute in small models.
- Up to 1.75× model-level speedup on Llama-3.2-1B. Measured with vLLM at batch 1, BF16 or W4A16, on an RTX 3500 Ada GPU.
- Likelihoods need Monte Carlo estimation.

Details the plan does not mention:
- The clusters are *equal-sized* spherical k-means clusters.
- FlashHead also reports a 1.31× speedup on **Qwen3-1.7B**, one of our main models. That is a direct comparison point for Figure 3.
- The paper notes that standard quantization methods deliberately leave the classification head unquantized. That supports the plan's §6.3 premise, but the default of our own toolchain still needs checking.

### ML.ENERGY Benchmark [37]
arXiv:2505.06371v2. NeurIPS 2025 Datasets and Benchmarks track (spotlight). Confirmed: it measures energy per complete response, because per-token energy hides differences in verbosity and output length between models and tasks. Steady-state per-token energy times the number of tokens is used only as a measurement method inside a run.

### Part-time Power Measurements [39]
arXiv:2312.02741v3. Confirmed: on A100 and H100, `nvidia-smi` samples power for only about 25% of the runtime.

Caveat for plan §6.5: the paper studies `nvidia-smi` power readings (`power.draw` and its variants). It does **not** evaluate NVML's cumulative energy counter (`nvmlDeviceGetTotalEnergyConsumption`). Our protocol uses that counter, and the claim that it avoids the part-time sampling error is our assumption, not a finding of [39]. T9 (repeatability) checks stability but not accuracy. We should validate the counter, for example against integrated `power.draw.instant` samples on a long fixed workload, and say in the paper that it is an assumption until then.

---

## Re-scan for certified entropy bounds without the full LM head (gap G4)

Searched on 2026-12-12 with arXiv API queries combining: entropy, bound, vocabulary, softmax, certified, partition function, output embedding, top-k, clustering, LM head, early exit.

**New prior art that must be cited: CSV-Decode** (D. Liu, S. Wang, Y. Yu, H. Wang, B. Lengerich. *CSV-Decode: Certifiable Sub-Vocabulary Decoding for Efficient Large Language Model Inference.* arXiv:2511.21702, v2 2026-07-26. Code: FastLM/CSV-Decode, no license file.)
- It clusters vocabulary embeddings offline and bounds each token's logit with centroid-plus-radius bounds via Cauchy-Schwarz. These are the same bounds as BEP steps 1 and 2 in plan §6.4.
- It opens only the clusters it needs, with sparse GEMV kernels, CUDA Graphs, and a fallback to the full head.
- It certifies (a) the exact top-k and (b) an ε bound on the total-variation distance of the approximate softmax.
- It does **not** bound entropy, and it does not target early-exit decisions. The word "entropy" does not appear in the paper.

**Consequence for Part G.** The bounding machinery is prior art. BEP's claim must narrow to:
1. Two-sided entropy bounds [H_min, H_max] derived from cluster bounds.
2. Certifying a threshold decision on an entropy statistic (including EAT's EMA variance) rather than a distribution approximation.
3. Use inside early-exit probes, with fallback.

Point 1 is less novel than it looks: a TV certificate already implies an entropy interval through a continuity bound for entropy (K. M. R. Audenaert, *A Sharp Fannes-type Inequality for the von Neumann Entropy*, J. Phys. A 40, 2007, arXiv:quant-ph/0610146; the classical case follows). A reviewer may ask why BEP is not just CSV-Decode plus that corollary. Its answer has to be tighter decision-specific bounds and an exit-decision soundness test (T8). Plan §2.3, §6.4, and §12.1 need edits (proposed in `citation-audit.md`).

Other hits, judged not overlapping:
- *Sequential Stopping Rules for LLM Reasoning* (arXiv:2612.04034, 2026-12-02). Uses e-process stopping with Type-I control for self-consistency votes. This is a new early-exit-adjacent theory paper, not on quantization or edge measurement. Worth a related-work line.
- *What Does Chain-of-Thought Entropy Measure? A Channel Audit of Scaffolding, Routing, and Content* (M. Papamichalis, R. Ruane; arXiv:2609.25039). Decomposes CoT entropy into scaffold and content channels. Relevant to interpreting EAT, not to bounds.
- No paper was found that evaluates existing early-exit methods under quantization with latency or energy measurement (the D+F overlap risk in plan §12.2). Only [5]'s appendix B touches this, as above.
