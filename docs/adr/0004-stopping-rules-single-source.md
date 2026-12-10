---
status: accepted
date: 2026-12-10
---

# Stopping rules are written once, in C++, and shared by online runs and replay

Each early-exit method is split into a signal extractor (needs the model, lives in NanoInfer) and a stopping rule (a pure function over the sequence of signals). Stopping rules live in one C++ library, `exitrules`. NanoInfer links it for online runs, and the C++ CLI `edgeexit-replay` links it to replay stored signals and write exit decisions as JSONL. Python only reads replay output; it never re-implements a rule.

If rules were written in both C++ and Python, the two would drift, and replay results would stop representing what was measured online.

## Consequences

- `exitrules` and `edgeexit-replay` do not depend on CUDA, so replay runs on any machine.
- Mandatory test: on the same trace, online exit decisions and `edgeexit-replay` decisions agree on 100% of queries.
- Threshold sweeps are run by `edgeexit-replay` over a configuration grid, not in Python.
