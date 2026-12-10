---
status: accepted
date: 2026-12-10
---

# Two tiers: C++/CUDA hot path, Python offline tooling, joined only by files and CLIs

Anything on the measured hot path (model execution, probes, stopping rules, sampling, timing, energy) is C++/CUDA in `nanoinfer/` with no Python at runtime. Offline work that never affects a measurement (building quantized checkpoints, producing golden files, tokenization and run specs, probe training, grading, statistics, plots) is Python in `edgeexit/`. The two tiers exchange only files (run specs, traces, signals, results) and command-line invocations, with no pybind, ctypes, or other bindings.

The scientific reason for "no Python" is to keep interpreter overhead out of every timing. Rewriting GPTQ, math-verify, or bootstrap statistics in C++ would cost months and change no number in the paper.

## Consequences

- The Python tier can use any library (AutoAWQ, GPTQModel, Transformers, math-verify), pinned with `uv.lock` in the project's own `.venv/`, not a shared global environment.
- Every file that crosses the boundary has a versioned schema documented in `docs/SPEC.md`.
