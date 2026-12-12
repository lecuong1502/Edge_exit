---
status: accepted
date: 2026-12-12
amends: 0003
---

# The sampler key includes a branch ID, so side branches can sample deterministically

ADR-0003 keys the Philox sampler by (seed, query, position). That key has no way to tell the main sequence apart from a side branch forked at the same prefix, so side branches could only decode greedily. The official Dynasor-CoT code samples its probes (temperature 0.6, top-p 0.95; see `docs/research/core-papers.md`). We extend the key to **(seed, query, branch, position)**, so every side branch draws from its own reproducible stream and Dynasor-CoT probes can be sampled as in the reference code.

The branch ID is derived only from what defines the branch's tokens, and never from execution order:
- The main sequence has branch ID 0. Its draws are exactly the draws ADR-0003 specified, so main traces do not change.
- A side branch's ID is built from its kind (trial answer, probe, exit answer, and so on), the index of its inserted string in the run spec (`probe_prompts` or `exit_suffixes`), a replica index (for repeated samples on the same fork), and the **fork position** (the position of the last prefix token).
- Position stays the absolute position in the sequence. The branch ID already separates the streams.

Because the ID depends on the fork position and not on a probe counter, a probe at a given checkpoint draws the same random numbers in the signal pass (replay) and in an online run, whichever checkpoints were visited before it. Two methods that fork at the same position with the same inserted string get the same draws. This matches the `nanoinfer answers` cache, which is already keyed by (query, position, suffix).

## Considered Options

- **Greedy side branches only** (keep ADR-0003 unchanged). Simplest, but Dynasor-CoT would deviate from its reference code. Its consistency rule then sees deterministic probe answers, which can agree more often than sampled ones and make it exit earlier.
- **Key side branches by a probe counter.** The counter differs between replay and online runs whenever a rule visits a different set of checkpoints, which breaks exact replay (T5).
- **A separate seed per method.** It couples the stream to the method rather than to the branch's tokens, so identical branches would not share cached results.

## Consequences

- Side-branch sampling is bitwise reproducible across batch size and sm_89 devices, like main-sequence sampling. T3 also checks sampled tokens on side branches.
- The run spec must carry sampling settings per branch kind, because probes and the main sequence can use different settings (SPEC §6.2).
- SPEC §4.3 defines the bit layout of the branch ID. Changing it after traces exist changes every side-branch draw, so it is versioned with the run-spec schema.
- The extra cost is a few integer operations per draw.
