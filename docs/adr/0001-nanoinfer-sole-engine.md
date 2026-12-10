---
status: accepted
date: 2026-12-10
---

# NanoInfer is the single engine for traces, signals, and measurement

Every latency, energy, trace, and signal number in EdgeExit comes from one engine, NanoInfer, which we write from scratch in this repository. The retention ratio ρ is only meaningful if probe cost and decode cost are measured in an engine whose overheads we fully understand and control, and if the traces we replay come from the same kernels we measure. NanoInfer generates traces (static batching), runs the signal pass, and does online runs at batch size 1.

## Considered Options

- **Hugging Face Transformers + static cache + CUDA graphs.** Easy access to hidden states and every quantization format, but a slow batch-1 path invites the reviewer objection that ρ reflects framework overhead.
- **vLLM.** Fast, but inserting probes and reading hidden states at batch 1 is awkward, and we do not control its kernels.
- **llama.cpp / GGUF.** The most realistic edge stack, but it has no AWQ, GPTQ, or FP8 formats, so the precision matrix would have to change to k-quants.
- **vLLM for traces, our engine for measurement.** Lets trace generation start sooner, but the replay check falls back to distribution-level agreement only. Rejected in favour of exact replay (see ADR-0003).

## Consequences

- Build steps B1–B2 wait until the engine reaches milestone N3 (see `docs/SPEC.md`), so the timeline in `docs/RESEARCH_PLAN.md` §14 was revised.
- Methods with public reference code (DEER, Dynasor, ROM) must be reimplemented in C++, so a fidelity check is required (see `docs/SPEC.md` §8).
- Reviewers will ask why not vLLM or llama.cpp. The answer is control over probe insertion, exact replay, and measured overhead. The paper should also report NanoInfer's batch-1 decode speed against a public engine, so ρ cannot be attributed to a slow engine.
