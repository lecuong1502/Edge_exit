# EdgeExit

EdgeExit asks whether early-exit methods for reasoning language models keep their savings on edge GPUs, where models are quantized, probing has real cost, and energy matters. This glossary fixes the vocabulary used across code, docs, and the paper.

## Generation and data

**Query**:
One benchmark problem paired with the prompt the model sees.
_Avoid_: Sample, example, item

**Trace**:
The full token sequence a model generates for one query under one (model, precision, seed, sampling config), from prompt to end of answer, with no early exit applied.
_Avoid_: Rollout, completion, transcript

**Run spec**:
A file that fully describes a batch of work in token IDs: the prompts, the inserted probe strings, the cue token sets, and the sampling settings.
_Avoid_: Job file, config (when this file is meant)

**Checkpoint**:
A position inside a trace where at least one early-exit method may make a decision.
_Avoid_: Probe point, step (when position is meant)

**Checkpoint kind**:
The rule that places checkpoints: at a cue token, at a reasoning-step boundary, every N tokens, or at every token.

**Cue**:
A token (or short token sequence) that marks reflection, such as "Wait" or "Hmm", used by some methods to place checkpoints.
_Avoid_: Trigger word, marker (when a cue is meant)

**Precision**:
One quantization configuration of a model: BF16, FP8, W4-AWQ, W4-GPTQ, or W3.
_Avoid_: Bit-width (when the full configuration is meant), quant level

**Quantized model**:
A model's weights at one precision other than BF16, built from its BF16 weights by `edgeexit.quant` and stored with a manifest of kind `quantized_model`.
_Avoid_: Checkpoint (which is a position inside a trace), quantized checkpoint

## Early-exit methods

**Early-exit method**:
An inference-time technique that ends a model's reasoning before it would naturally stop, made of a signal extractor and a stopping rule.
_Avoid_: Exit strategy, early-stopping technique

**Signal**:
A value computed at a checkpoint that tells a method how ready the model is to answer (an entropy, a confidence, a probe score, a trial answer).
_Avoid_: Feature, score (when the general concept is meant)

**Signal extractor**:
The part of a method that runs the model to produce a signal at a checkpoint.
_Avoid_: Probe (when the extractor as a whole is meant)

**Probe**:
The extra model work a signal extractor does at one checkpoint. A probe is generation-based (P1), logit-based (P2), or hidden-state-based (P3).

**Stopping rule**:
The part of a method that reads the sequence of signals for one trace and decides, at each checkpoint, whether to exit.
_Avoid_: Policy, criterion

**Pure stopping rule**:
A method that never changes the tokens generated before it exits, so it can be replayed exactly over a stored trace.

**Steering method**:
A method that changes the generation distribution itself (for example by suppressing cue tokens), so it cannot be replayed and must run online.
_Avoid_: Early-exit method (for these)

**Exit suffix**:
The tokens a method appends when it exits (such as `</think>` plus an answer prompt) before the exit answer is generated.

**Exit answer**:
The answer the model produces after a method exits at a given checkpoint.
_Avoid_: Trial answer (unless it is DEER's in-flight trial answer)

**Side branch**:
A short continuation forked from a prefix of a trace (a trial answer, a probe's decoding, or an exit answer) that reuses the prefix's KV cache and never changes the main sequence. Each side branch has its own sampler stream, identified by its branch ID (ADR-0009). It reads the prefix's KV entries in place (ADR-0010).
_Avoid_: Rollout, sub-generation

**Trial answer**:
An answer generated on a side branch during reasoning, used as a signal and then discarded (DEER, Dynasor-CoT).

## Pipeline stages

**Signal pass**:
A run of the engine over stored traces that computes every registered signal at its checkpoints.

**Replay**:
Applying a stopping rule to the stored signals of a trace to find where it would exit, without running the model.
_Avoid_: Simulation, offline evaluation

**Online run**:
Running a method live, at batch size 1, on the measurement GPU, to measure its latency and energy.
_Avoid_: Live eval, real run

**Golden file**:
Reference tensors produced by the Python oracle and used by engine tests to check numerical correctness.

**Oracle**:
The Hugging Face Transformers implementation used only as a reference: to produce golden files and to check greedy output. It never runs in a measurement.

**Fidelity check**:
The two-level comparison between an original method implementation and our reimplementation: signal values on identical prefixes, and outcomes on a query subset.

## Metrics

**Retention ratio (ρ)**:
Latency saved divided by tokens saved, both relative to full reasoning; it says how much of a method's token savings survives as wall-clock time.

**Exit regret**:
The tokens a method spends beyond the earliest checkpoint at which exiting would still give a correct answer.

**False early exit**:
An exit after which the answer is wrong although the full trace's answer was correct.

**AE-AUC**:
The area under a method's accuracy–energy Pareto curve, used to compare methods with one number.

## Bounded-Entropy Probe

**Bounded-Entropy Probe (BEP)**:
A logit-based signal extractor that bounds next-token entropy from a clustered vocabulary instead of running the full LM head.
_Avoid_: Approximate entropy, fast entropy

**Hot cluster**:
A vocabulary cluster whose tokens BEP scores exactly because its logit upper bound is high.

**Fallback**:
BEP running the full LM head because its entropy bounds could not decide the threshold comparison.

## Hardware and budget

**Measurement GPU**:
The RTX 4050 Laptop GPU on which every latency and energy number is measured.

**Trace GPU**:
Any sm_89 GPU that is allowed to produce traces and signals, because its output is bitwise identical to the measurement GPU's.

**Rental gate**:
The evidence checklist that must be met, and approved by the author, before any paid GPU is rented.
