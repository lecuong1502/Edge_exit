---
status: accepted
date: 2026-12-21
---

# W4 runs on our own GEMV, not on Marlin

ADR-0003 expected W4 to run on a vendored Marlin, audited or patched for batch and SM invariance. The audit ([`docs/research/marlin-audit.md`](../research/marlin-audit.md)) found that Marlin cuts sums at places that depend on the SM count (the original for every output, vLLM's fork for part of them), and picks its tile shape from the batch size. Both could be pinned. But the original Marlin supports neither BF16 activations nor AWQ's zero points, so we would have to vendor vLLM's fork, replace its PyTorch host code, and carry patches to its partitioning.

We write our own W4 GEMV instead (`nanoinfer/kernels/gemv_w4.h`), built like the BF16 one: one warp computes one output for all rows, in an order set only by the layer's input size, with no split-K, no atomics, and no tile choice. The author decided this on 2026-12-21 (issue #16).

## Considered Options

- **Vendor vLLM's Marlin fork, with the grid and tiles pinned.** It uses tensor cores, so large batches may be faster. But it rounds dequantized weights to BF16, needs lock buffers, and its invariance would rest on undocumented tensor-core behaviour.
- **Vendor the original Marlin.** It would need BF16 and zero-point support, which is close to rewriting the kernel.

## Consequences

- There is no new third-party code for W4.
- The kernel dequantizes exactly in FP32: no weight is rounded, as in the FP32 reference of the golden files.
- It uses FP32 multiply-adds, not tensor cores. Batch-1 decode should be bound by memory, where this costs little. Static batches of up to 16 may run slower than Marlin would. We did not measure Marlin.
- If trace generation at W4 turns out to be too slow, a tensor-core kernel can replace this one. That changes every W4 trace.
