---
status: accepted
date: 2026-12-21
---

# FP8 runs on our own GEMV, in FP32 arithmetic

ADR-0003 rules out cuBLASLt unless it is proven batch and SM invariant, and expected us to write our own FP8 GEMV. We do (`nanoinfer/kernels/gemv_fp8.h`). It is the W4 and W3 kernel of ADR-0011 and ADR-0012 with another way to read the weights, so all three have one reduction order.

It multiplies in FP32 and uses no FP8 matrix instructions. compressed-tensors, whose format our FP8 models use, defines the input a layer reads as BF16(y × s), where y is the FP8 value and s the row's scale. That last rounding means the input is not exactly an FP8 value times a scale, so a product of FP8 values would compute a slightly different function. The engine follows the definition bit for bit (`docs/SPEC.md` §6.8), which is also what the golden sets use.

## Considered Options

- **cuBLASLt.** We did not try to prove it invariant. It is closed source, so a passing test on one GPU would not show what it does on another SM count.
- **Our own kernel with FP8 matrix instructions.** It would leave out the rounding of y × s, and its reduction would need its own invariance argument. It might be faster; we did not measure it.

## Consequences

- FP8 latency and energy on NanoInfer are those of this FP32 kernel, not of an FP8 matrix-multiply library. This matters when precisions are compared.
- A change to the shared kernel's reduction order changes every W4, W3, and FP8 trace.
