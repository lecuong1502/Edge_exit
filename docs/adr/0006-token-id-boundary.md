---
status: accepted
date: 2026-12-10
---

# NanoInfer works in token IDs only

NanoInfer has no tokenizer. The Python tier renders chat templates, tokenizes prompts and inserted probe strings, and writes cue and delimiter token-ID sets into the run spec. The engine detects cues and compares answers (for example Dynasor-CoT's stability check) as token-ID sequences, and all detokenization and grading happen offline in Python.

A C++ byte-level BPE with Qwen and Llama pre-tokenizer regexes, plus Jinja chat templates, would add scope without changing any measured number.

## Consequences

- Known deviation: the same answer string can tokenize to different ID sequences, which token-level comparison treats as "not stable". Its frequency is measured in the Dynasor-CoT fidelity check and reported.
- Mandatory test: run-spec token IDs equal the IDs that Hugging Face's tokenizer and chat template produce for the same query.
