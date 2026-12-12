---
status: accepted
date: 2026-12-10
amended-by: 0009
---

# NanoInfer is bitwise deterministic across batch size and GPU, on sm_89 only

Every kernel on NanoInfer's decode path must produce bitwise-identical results for a given sequence, whatever the batch size and the GPU's SM count. In practice this means a fixed reduction order, no atomics in reductions, and no split-K or tiling choice that depends on batch size or hardware. The sampler is a counter-based RNG (Philox) keyed by (seed, query, position), so a sequence's random draws do not depend on what else is in the batch. (ADR-0009, 2026-12-12, extends the key to (seed, query, branch, position) so side branches can sample.) We build and support only sm_89 (Ada).

This is what makes exact replay possible: a trace generated at batch 4 on a rented RTX 4090 is bitwise identical to the same query run online at batch 1 on the RTX 4050, so a pure stopping rule exits at exactly the same position in replay and online.

## Considered Options

- **Deterministic only for a fixed (GPU, batch size).** Forces all traces to be generated at batch 1 on the laptop, roughly 300–400 GPU-hours.
- **Distribution-level replay check only.** Removes the main reason for ADR-0001.

## Consequences

- Vendored kernels (Marlin, exllamav2) must be audited or patched for batch and SM invariance. cuBLAS and cuBLASLt cannot be used on the decode path unless proven invariant, so we expect to write our own FP8 GEMV.
- Mandatory tests: bitwise identity of logits at batch 1 vs batch 4, and between the RTX 4050 and any trace GPU, before that GPU's traces are used.
- Other architectures (sm_80, sm_90) are out of scope: ptxas may compile differently, and FP8 tensor cores need Ada or newer.
- Decode at batch ≤ 8 is memory-bound GEMV, so the expected speed cost is small. This must be measured, not assumed.
