---
status: accepted
date: 2026-12-19
---

# Side branches read the prefix KV in place, through a per-sequence address map

DEER trial answers, Dynasor-CoT probes, and exit answers fork a short side branch from a prefix of the main sequence, often at every step boundary. The branch must see the prefix's keys and values, must never change the main sequence (SPEC §4.3), and must keep the main sequence bitwise identical to a run without branches (ADR-0003).

We give each sequence a `KvSequence`: positions before `shared` live at entries `shared_first + t` (another sequence's), later positions at `own_first + (t - shared)`. Attention and `kv_store` look up each token's entry through it. A side branch points `shared_first` at its main sequence and `own_first` at a fixed pool of scratch entries, so it reads the prefix in place and writes only its own tokens. Only addresses change, never the order of a sum, so a branch gives the bits that its tokens give when appended to the main sequence.

The pool is static: a fixed number of branches, each with a fixed number of tokens after its prefix, allocated with the cache. A branch forks only from a main sequence. The main sequence may keep decoding while a branch lives, but may not rewrite a position at or before a live branch's fork.

## Considered Options

- **Copy the prefix into the branch's own entries at fork time.** Needs no kernel change, but each branch then needs entries for the whole context, about 0.94 GB at 32K tokens for R1-Distill-Qwen-1.5B (estimate from `config.json` shapes, SPEC §4.5), and each fork copies the whole prefix. At about 28 KB per token, an 8K-token prefix is about 235 MB per fork (estimate, same source), repeated at every check. Neither fits a 6 GB GPU and a per-step probe.
- **Paged KV with a block table, as in vLLM.** Shares prefixes too, and handles variable lengths. It adds a page size and a table lookup per token, and allocation at run time. With static sizes and at most 16 sequences, a contiguous main sequence plus one contiguous scratch region per branch is enough.
- **Fork from side branches too.** No method in the plan needs a branch of a branch, and it would make a prefix span more than two regions.

## Consequences

- The attention and `kv_store` interfaces take a `KvSequence` per row instead of a slot index. A row past its sequence's entries gives NaN in attention and is dropped by `kv_store`, so a branch cannot write into another sequence even if a host-side check were missed.
- `runtime::KvCache` checks every write before it runs and records it after, and refuses a fork when every scratch branch is live. Callers size the pool from the side-branch settings in the run spec (inserted string plus `max_new_tokens`).
- If a future method needs nested branches or many more live branches than the pool holds, this decision has to be revisited (paged KV is the likely replacement).
