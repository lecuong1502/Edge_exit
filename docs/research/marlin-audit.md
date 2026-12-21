# Marlin: audit for batch and SM invariance

Audit for issue #16. ADR-0003 allows a vendored kernel on the decode path only if its results depend on neither the batch size nor the GPU's SM count. The outcome is [ADR-0011](../adr/0011-own-w4-gemv.md): W4 runs on our own GEMV.

- **Checked on:** 2026-12-21, by reading the source. Neither kernel was built or run here.
- **Versions read** (both Apache-2.0):
  - the original, [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) at commit `1f25790bdd49fba53106164a24666dade68d7c90`: `marlin/marlin_cuda_kernel.cu` (822 lines);
  - the fork in [vLLM](https://github.com/vllm-project/vllm) at commit `3badf95402287289ef160feb5ab2d76e97bbd358`: `csrc/quantization/marlin/` (about 4,000 lines, with the repacking code and the kernel generator).

## Findings

| Question | Original | vLLM fork |
|---|---|---|
| Does the order of a sum depend on the SM count? | **Yes.** The grid has one block per SM (line 768), and each block takes a stripe of `ceildiv(k_tiles * n_tiles * parallel, gridDim.x)` tiles (line 225). Where a column's sum over k is cut into partial sums therefore moves with the SM count. | **Yes.** The same stripes (`marlin_template.h` line 350), after a first part of whole columns. |
| Is anything rounded at those cuts? | Yes. Partial sums go between blocks through the FP16 output buffer (line 560). | Yes, unless `use_fp32_reduce` is set. |
| Does the tile shape depend on the batch size? | Yes: 128 × 128 up to 16 rows, else 64 × 256 (line 755). | Yes. There are separate lists for small and large batches, a variant for up to 8 rows, and a further choice from the SM count and shared memory (`marlin.cu`). |
| Are there atomics in reductions? | No. An atomic add only passes a lock from block to block, in a fixed order. | Optional: `use_atomic_add` adds partial sums with atomics, in no fixed order. |
| Activations | FP16 only | FP16 or BF16 |
| Zero points (W4-AWQ) | No, symmetric only | Yes |
| Weights | dequantized to FP16 | dequantized to the activation type, so `(q - zero) × scale` is rounded to BF16 |
| Host code | standalone CUDA function | written against PyTorch's C++ API |

## Can it be made invariant?

Probably. Up to 16 rows, fixing the number of blocks and the tile shape as constants, and in the fork also the row variant and both reduction flags, makes the partition depend only on the layer's shape. What would remain is to show that a tensor-core `mma` gives a row the same bits wherever the row sits in its 16-row block. NVIDIA does not document that, so it would rest on tests.

But the original cannot run our models: activations are BF16, and W4-AWQ has zero points. The fork can. Vendoring it means taking its kernel template and headers, replacing its PyTorch host code with our own launcher and repacking code, and carrying those patches.
