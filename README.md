# EdgeExit

**Does early exit survive the edge?** EdgeExit is a benchmark and toolkit for evaluating early-exit methods for reasoning language models on consumer/edge GPUs, under realistic deployment conditions: quantized weights, non-trivial probe overhead, and measured energy.

> **Status:** 🚧 Research in progress (target: EMNLP 2027). Design accepted; implementation starting. No results have been published yet.

## Overview
Early-exit methods (e.g., DEER, Dynasor-CoT, EAT, hidden-state probes) cut overthinking in reasoning models, but are usually evaluated on full-precision models in datacenters and report only token savings. EdgeExit asks whether those savings hold on edge hardware.

The project has three parts:
- **EdgeExit-Bench**: a unified evaluation framework with a probe-aware cost model, exact offline replay of stopping rules, and per-query energy measurement.
- **Quantization × early-exit study**: how BF16 / FP8 / INT4 / INT3 quantization affects stopping-signal calibration and savings.
- **Bounded-Entropy Probe (BEP)**: certified bounds on next-token entropy from a clustered vocabulary, falling back to the full LM head only when the bounds are inconclusive.

## Documentation
- [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md): research questions, hypotheses, related work, paper plan
- [`docs/SPEC.md`](docs/SPEC.md): system specification (modules, CLIs, data contracts, tests, milestones)
- [`docs/adr/`](docs/adr/): architecture decision records
- [`CONTEXT.md`](CONTEXT.md): project glossary
- [`AGENTS.md`](AGENTS.md): instructions for AI coding agents

## Architecture
EdgeExit has two tiers that communicate only through files and command-line tools:
- **NanoInfer** (`nanoinfer/`, C++20/CUDA): our own inference engine, written from scratch. It generates traces, computes stopping signals, and measures latency and energy, with no Python on any measured path. Its kernels are bitwise deterministic across batch sizes and sm_89 GPUs, so offline replay of stopping rules matches online runs exactly.
- **Offline tooling** (`edgeexit/`, Python): quantized checkpoints, tokenization, probe training, grading, and analysis.

## Repository structure
```
.
├── nanoinfer/        # C++/CUDA engine (sm_89 only)
│   ├── src/          # io, model, kernels (incl. BEP), quant, runtime, signals, steering, measure
│   ├── exitrules/    # stopping rules, shared by online runs and replay
│   ├── tools/        # CLIs: nanoinfer, edgeexit-replay
│   └── tests/        # GoogleTest
├── edgeexit/         # Python offline tier: runspec, quant, oracle, probes, fidelity, eval, analysis
├── configs/          # run, sweep, and model configs
├── third_party/      # vendored code with licenses
├── data/             # git-ignored: checkpoints, traces, signals, results
└── docs/             # research plan, spec, ADRs
```

## Getting started
_Coming soon._

## Hardware and models
- Measurement GPU: NVIDIA RTX 4050 Laptop GPU (6 GB, Ada / sm_89). NanoInfer supports sm_89 GPUs only.
- Models: DeepSeek-R1-Distill-Qwen-1.5B, Qwen3-1.7B, and OpenReasoning-Nemotron-1.5B, plus Llama-3.1-Nemotron-Nano-4B-v1.1 as an out-of-family subset.

## Language policy
All documents, code, comments, commit messages, issues, and pull requests in this repository are written in **English**.

## Citation
If you use this work, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

## License
Code is released under the [Apache License 2.0](LICENSE).
