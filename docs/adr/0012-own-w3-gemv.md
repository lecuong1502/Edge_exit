---
status: proposed
date: 2026-12-21
---

# W3 runs on our own GEMV, not on exllamav2

ADR-0003 expected W3 to run on a vendored exllamav2, audited or patched for batch and SM invariance. The audit ([`docs/research/exllamav2-audit.md`](../research/exllamav2-audit.md)) found that it adds partial sums with FP16 atomics, so its results depend on the order in which blocks finish, and that it picks its block size by timing itself at run time. It also cannot read our W3 models: its GPTQ kernel is 4-bit only, and its EXL2 format cannot hold a BF16 scale per output and group.

So we write our own W3 GEMV (`nanoinfer/kernels/gemv_w3.h`). It is the W4 kernel of ADR-0011 with another way to read the integers: both formats share one kernel template, and so one reduction order.

## Considered Options

- **Vendor exllamav2 and patch it.** The reduction, the block size, the activation type, and the scales would all change, which leaves little of the original. The project is also archived.
- **Convert our W3 models to EXL2.** This would round every scale, so the engine would run a different model from the one that `edgeexit.quant` built and checked.

## Consequences

- There is no new third-party code for W3.
- W3 weights are uploaded exactly as compressed-tensors stores them, and dequantized exactly in FP32.
- A change to the shared kernel's reduction order changes every W4 and W3 trace.
- We did not measure exllamav2's speed.
