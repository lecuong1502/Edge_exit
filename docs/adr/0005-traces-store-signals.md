---
status: accepted
date: 2026-12-10
---

# Traces store signals, not raw tensors

A stored trace holds token IDs, the logprob of each sampled token, and the value of each registered signal at its checkpoints (one scalar per token for per-token detectors such as ROM). Raw hidden states are stored only for the dev/train split, only at checkpoints, to train hidden-state probes. Full logits are never stored. Every trace and signal file carries a versioned manifest (NanoInfer commit, model, precision, seed, sampling config, extractor names and versions), and `edgeexit-replay` refuses to run on a mismatch.

Storing last-layer hidden states for every token would take about 400 GB for the planned matrix. Storing only token IDs would turn every replay into a GPU job.

## Consequences

- Adding a method or retraining a probe means re-running the signal pass. Determinism (ADR-0003) makes this safe, but it costs GPU time, especially for generation-based probes (DEER, Dynasor).
- Data lives in `data/`, which git ignores. It is published as a Hugging Face Hub dataset at release.
