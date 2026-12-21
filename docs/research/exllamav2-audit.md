# exllamav2: audit for batch and SM invariance

Audit for issue #17. ADR-0003 allows a vendored kernel on the decode path only if its results depend on neither the batch size nor the GPU's SM count. The outcome is [ADR-0012](../adr/0012-own-w3-gemv.md): W3 runs on our own GEMV.

- **Checked on:** 2026-12-21, by reading the source. The kernels were not built or run here.
- **Version read:** [turboderp-org/exllamav2](https://github.com/turboderp-org/exllamav2) at commit `7dc12af3a81f34ac3f27cd7602ed539b638933ca` (2026-03-04, version 0.3.2, MIT). Its README says that the project is archived and that development continues in ExLlamaV3, which we did not read.
- Paths below are in `exllamav2/exllamav2_ext/`.

## Findings

| Question | Answer |
|---|---|
| Is a sum cut into parts? | **Yes, always.** Blocks split the inputs as well as the outputs (`gridDim.z` in `cuda/q_gemm.cu`), in steps of 32 or 64 inputs for the EXL2 format and 128 for GPTQ. |
| Are there atomics in reductions? | **Yes.** Every block adds its partial sums to the FP16 output with `atomicAdd`, in whatever order the blocks finish (end of `cuda/q_gemm_kernel.cuh` and of `cuda/q_gemm_kernel_gptq.cuh`). So even two runs on one GPU may differ. |
| Is a tile size chosen at run time? | **Yes.** For EXL2, the launcher times block sizes 32 and 64 on the first calls of each shape and row count, then keeps the faster one, or a fixed fallback if the timings are noisy or close (`cuda/q_gemm_autotune.cuh`). |
| Does the path depend on the batch size? | **Yes.** Above 32 rows it can dequantize to FP16 and call cuBLAS instead (`MAX_Q_GEMM_ROWS`). |
| Activations | FP16 only |
| Can it read our W3 models? | **No.** The GPTQ kernel reads 4-bit integers only. The EXL2 kernel does read 3-bit integers, but a group's scale is `(s + 1)²` for a 4-bit integer `s`, times a maximum shared by all outputs, which cannot hold our BF16 scale per output and group. |

## Can it be made invariant?

Not with a small patch. The atomic FP16 additions would have to become a fixed-order reduction, the block size a constant, the activations BF16, and the scales another format. What is left of the kernel after that is the unpacking of 3-bit integers.
