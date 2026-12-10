---
status: accepted
date: 2026-12-10
---

# Paid compute is capped at $30 and gated by evidence and the author's approval

The project's paid-compute budget is $30 in total, intended for an sm_89 RTX 4090 (or another sm_89 GPU) to generate traces and run the signal pass. Nothing is rented until all of the following are recorded in a file under `docs/` and the author approves explicitly:

1. Bitwise batch-invariance tests pass on the RTX 4050.
2. A laptop pilot has measured real tokens per second for each model and precision.
3. The projected laptop time for the matrix exceeds about 150 hours.
4. A current price quote shows a total projected cost of at most $30.

Free cloud GPUs (T4, P100) are sm_75 or older, so they cannot produce traces that are bitwise identical to the measurement GPU's (ADR-0003). AI agents never rent, start, or pay for any resource themselves.

## Consequences

- If the gate is not met, all traces are generated on the laptop overnight and the matrix is trimmed (W4-GPTQ on one model only, GSM8K subsampled to 500 queries).
- Cross-checking on a second GPU (`docs/RESEARCH_PLAN.md` §10) reuses the rented GPU when one exists.
