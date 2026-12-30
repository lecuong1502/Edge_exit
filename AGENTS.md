# AGENTS.md

Instructions for AI coding agents working in this repository (Claude Code, Codex, Cursor, Copilot, and others). Human contributors should read [`CONTRIBUTING.md`](CONTRIBUTING.md).

## What this project is

EdgeExit is a research codebase for an EMNLP 2027 paper: **"Does Early Exit Survive the Edge?"** It measures whether early-exit methods for reasoning LLMs (DEER, Dynasor-CoT, EAT, hidden-state probes, …) keep their savings on a 6 GB laptop GPU under quantization, once probe overhead and energy are measured. It also proposes the Bounded-Entropy Probe (BEP).

Read these before non-trivial work:

| File | What it holds |
|---|---|
| [`docs/SPEC.md`](docs/SPEC.md) | What we build: modules, CLIs, data contracts, tests, milestones |
| [`docs/adr/`](docs/adr/) | Why the architecture is the way it is. **ADRs override the spec and the plan.** |
| [`CONTEXT.md`](CONTEXT.md) | Glossary. Use these terms exactly in code, docs, and commits. |
| [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md) | Research questions, hypotheses, related work, paper outline |

Status: design accepted on 2026-12-10; build scaffold in place (#2). Milestones N1–N3 are done (#22). The current work is **B3–B6** (see `docs/SPEC.md` §10).

## Architecture in one screen

- **Tier 1: `nanoinfer/` (C++20/CUDA, sm_89 only).** Our own engine, written from scratch. It generates traces, runs the signal pass, generates exit answers, and does online runs with latency and energy measurement. **No Python at runtime** (ADR-0001, ADR-0002).
- **`nanoinfer/exitrules/`** is the only place stopping rules are implemented. Online runs and the `edgeexit-replay` CLI both link it. Never re-implement a rule in Python (ADR-0004).
- **Tier 2: `edgeexit/` (Python 3.12).** Offline only: quantized checkpoints, HF golden files, run specs (tokenization), probe training, fidelity checks, grading, statistics, plots.
- The tiers exchange only **files and CLI calls**, never bindings. Every file that crosses the boundary has a versioned manifest (`docs/SPEC.md` §6).
- The engine works in **token IDs only**; tokenization and chat templates live in Python (ADR-0006).
- Traces store **signals, not raw tensors**. Data lives in `data/` and is never committed (ADR-0005).

## Hard invariants (do not break, do not "fix")

1. **Bitwise determinism (ADR-0003).** Every kernel on the decode path must give bitwise-identical results regardless of batch size or SM count: fixed reduction order, no atomics in reductions, no runtime split-K or tile choice based on batch size or hardware. The sampler is Philox keyed by (seed, query_id, branch_id, position); the main sequence has branch_id 0 (ADR-0009). Do not add cuBLAS/cuBLASLt or any vendored kernel to the decode path without a passing T3/T4 test. A "faster" non-deterministic kernel is a bug, not an optimization.
2. **sm_89 only.** Do not add other architectures to the build.
3. **No Python on any measured path.**
4. **One source of truth for stopping rules**: `exitrules`.
5. **Model matrix is fixed by ADR-0007.** Main matrix: R1-Distill-Qwen-1.5B, Qwen3-1.7B, OpenReasoning-Nemotron-1.5B, all with BF16 KV. Extension subset: Nemotron-Nano-4B at W4-AWQ with FP8 KV, compared within that model only.

## Environment and commands

- GPU: NVIDIA RTX 4050 Laptop GPU, 6 GB, sm_89, driver 580. CUDA toolkit 12.9 (`nvcc`).
- Python: use the project's own `.venv/` (Python 3.12), managed with `uv` (`pyproject.toml` + `uv.lock`). **Do not use a shared global `~/.venv`** for this project, even if a global instruction says so; the quantization stack needs pinned, isolated versions.
- Build and test commands. Ninja and clang-format come from the project's dev dependencies, so run them through `uv run`; only CMake ≥ 3.28 and the CUDA toolkit are system requirements.
  ```bash
  uv sync                                                     # Python tier + ninja + clang-format
  uv run cmake -S . -B build -G Ninja                         # builds sm_89 SASS only (89-real); CUDA 12.9.x required
  uv run cmake --build build
  ctest --test-dir build --output-on-failure                  # all C++ tests ("gpu"-labelled ones need the sm_89 GPU)
  ctest --test-dir build -LE gpu                              # skip tests labelled "gpu"
  uv run pytest                                               # Python tests
  uv run ruff check . && uv run ruff format --check .
  uv run clang-format --dry-run -Werror $(git ls-files '*.cu' '*.cuh' '*.cpp' '*.h')
  ```
- Configure with `-DEDGEEXIT_ENABLE_CUDA=OFF` to build only the CUDA-free targets (`exitrules`, `nanoinfer_core`, `nanoinfer_testing`); this is what CI does, since hosted runners have no GPU.
- `nanoinfer device` prints device 0 and fails unless it is sm_89.
- Label any test that needs a GPU `gpu` (see `nanoinfer/CMakeLists.txt`), so `ctest -LE gpu` and CI keep working.
- Mandatory tests T1–T9 are defined in `docs/SPEC.md` §9. A new kernel needs a T1 test against a golden file before it is used anywhere.

## What you may do without asking

- Write code, tests, and docs that follow the spec and ADRs.
- Build, and run unit tests.
- Run GPU jobs on the laptop that take **≤ 15 minutes**.
- Commit to a `feat/…`, `fix/…`, or `exp/…` branch using Conventional Commits in English.

## Ask the author first

- GPU jobs longer than 15 minutes, or anything overnight. The laptop is the measurement GPU, and its thermal state matters.
- `git push`, opening PRs, and any change on `main`.
- Editing `docs/RESEARCH_PLAN.md`, editing or superseding an accepted ADR, or changing a data schema version.
- Deleting anything under `data/`.
- Vendoring a new third-party dependency. Check its license, pin its version, and add its LICENSE under `third_party/`.
- Anything that needs root (clock locking, RAPL access, driver settings).

## Never

- **Fabricate or hand-edit results.** Every number in docs, tables, figures, or paper text must come from a script in this repo and point to a run ID and results file. If a number is an estimate, label it as an estimate.
- Add a citation you have not verified against arXiv or the ACL Anthology (title, authors, ID). Do not copy text, figures, or tables from papers; paraphrase and cite.
- Rent, start, or pay for any cloud resource. Paid compute goes through the rental gate in ADR-0008, and only the author approves it.
- Commit `data/`, model weights, large binaries, `.env`, or secrets.
- Use Python on a measured path, or put a non-deterministic kernel on the decode path.
- Write non-English text into the repository.

## Language

Everything in the repository is **English**: code, comments, docs, commits, issues, PRs, logs, and paper drafts. The author chats with agents in **Vietnamese**, so reply in Vietnamese in chat, but write or translate everything that enters the repo into English.

## Conventions

- Use the glossary terms from `CONTEXT.md` (for example "trace", not "rollout"; "stopping rule", not "policy").
- Each method module cites its paper (title, authors, arXiv ID) and states whether it was reimplemented from reference code or from the paper. Record every deviation.
- If a decision is hard to reverse, would surprise a future reader, and came from a real trade-off, propose a new ADR in `docs/adr/` (next number, short format) rather than burying it in code.
- When the spec and the code disagree, stop and ask. Do not silently pick one.
