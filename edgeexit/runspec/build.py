"""Build, write, read, and check run specs (docs/SPEC.md §6.2, ADR-0006).

A run spec directory holds ``runspec.json`` (global fields), ``queries.jsonl`` (one record per
query), and ``manifest.json`` (SPEC §6.1). The engine reads token IDs only; ``gold_answer`` and
``meta`` are for grading and analysis.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from edgeexit.manifest import new_manifest, read_manifest, write_manifest
from edgeexit.runspec.benchmarks import Query
from edgeexit.runspec.config import BenchmarkConfig, ModelConfig, RunSpecConfig
from edgeexit.runspec.patterns import (
    TokenTable,
    cue_patterns,
    encode,
    string_alternatives,
    tokens_containing,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

HEADER_FILE = "runspec.json"
QUERIES_FILE = "queries.jsonl"
MAX_QUERY_ID = 2**32 - 1  # query_id is the u32 counter word of the Philox key (SPEC §4.3)


@dataclass
class RunSpec:
    header: dict[str, Any]
    queries: list[dict[str, Any]]


def prompt_ids(tok: PreTrainedTokenizerBase, model: ModelConfig, prompt: str) -> list[int]:
    """Render the chat template to text, then tokenize it without adding special tokens again."""
    text = tok.apply_chat_template(
        model.messages(prompt), tokenize=False, add_generation_prompt=True, **model.template_kwargs
    )
    return encode(tok, text)


def _inserted(tok: PreTrainedTokenizerBase, strings) -> list[dict[str, Any]]:
    return [
        {"variant": k, "name": s.name, "text": s.text, "ids": encode(tok, s.text)}
        for k, s in enumerate(strings)
    ]


def build_runspec(
    tok: PreTrainedTokenizerBase,
    model: ModelConfig,
    bench: BenchmarkConfig,
    cfg: RunSpecConfig,
    queries: Sequence[Query],
    *,
    eos_ids: Sequence[int],
) -> RunSpec:
    if len(queries) > MAX_QUERY_ID + 1:
        raise ValueError(f"{len(queries)} queries do not fit a u32 query_id")
    table = TokenTable.of(tok)
    sampling = {"main": model.sampling.as_dict()} | {
        name: kind.sampling.as_dict() for name, kind in cfg.branch_kinds.items()
    }
    header = {
        "query_count": len(queries),
        "model": {
            "name": model.name,
            "model_id": model.model_id,
            "revision": model.revision,
            "system_prompt": model.system_prompt,
            "template_kwargs": model.template_kwargs,
            "chat_template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        },
        "benchmark": {
            "name": bench.name,
            "repo": bench.repo,
            "revision": bench.revision,
            "files": bench.files,
            "split": bench.split,
            "prompt_template": bench.prompt_template,
        },
        "vocab_size": len(tok),
        "eos_ids": list(eos_ids),
        "think_end_ids": string_alternatives(tok, cfg.think_end),
        "step_boundary_ids": tokens_containing(table, cfg.step_boundary),
        "cue_ids": {c.name: cue_patterns(tok, table, c) for c in cfg.cues},
        "cue_sets": cfg.cue_sets,
        "probe_prompts": _inserted(tok, cfg.probe_prompts),
        "exit_suffixes": _inserted(tok, cfg.exit_suffixes),
        "answer_delimiters": [
            {"name": s.name, "text": s.text, "alternatives": string_alternatives(tok, s.text)}
            for s in cfg.answer_delimiters
        ],
        "sampling": sampling,
        "branch_kind_codes": {name: kind.code for name, kind in cfg.branch_kinds.items()},
    }
    records = [
        {
            "query_id": i,
            "source_id": q.source_id,
            "prompt_ids": prompt_ids(tok, model, q.prompt),
            "gold_answer": q.gold_answer,
            "meta": q.meta,
        }
        for i, q in enumerate(queries)
    ]
    return RunSpec(header, records)


def _versions(*libs: str) -> dict[str, str]:
    out = {}
    for lib in libs:
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            out[lib] = "not installed"
    return out


def write_runspec(
    out: str | Path,
    spec: RunSpec,
    *,
    sources: Sequence[Mapping[str, Any]],
    replace: bool = False,
) -> dict[str, Any]:
    """Write the run spec and its manifest; refuse an existing one unless ``replace``."""
    out = Path(out)
    model, bench = spec.header["model"], spec.header["benchmark"]
    manifest = new_manifest(
        "runspec",
        model_id=model["model_id"],
        model_revision=model["revision"],
        benchmark=bench["name"],
        split=bench["split"],
        sources=list(sources),
        libraries=_versions("transformers", "tokenizers"),
    )
    if (out / "manifest.json").exists() and not replace:
        # Let write_manifest raise its usual error before any data file is touched.
        write_manifest(out, manifest, files=[], replace=False)
    out.mkdir(parents=True, exist_ok=True)
    (out / HEADER_FILE).write_text(json.dumps(spec.header, indent=1, ensure_ascii=False) + "\n")
    with open(out / QUERIES_FILE, "w", encoding="utf-8") as f:
        for record in spec.queries:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return write_manifest(out, manifest, files=[HEADER_FILE, QUERIES_FILE], replace=replace)


def read_runspec(
    directory: str | Path,
    *,
    expect: Mapping[str, Any] | None = None,
    verify_files: bool = True,
) -> RunSpec:
    directory = Path(directory)
    read_manifest(directory, kind="runspec", expect=expect, verify_files=verify_files)
    header = json.loads((directory / HEADER_FILE).read_text())
    lines = (directory / QUERIES_FILE).read_text(encoding="utf-8").splitlines()
    return RunSpec(header, [json.loads(line) for line in lines if line])


def check_runspec(
    spec: RunSpec,
    tok: PreTrainedTokenizerBase,
    model: ModelConfig,
    queries: Sequence[Query],
    cfg: RunSpecConfig,
) -> list[str]:
    """T6 (SPEC §9): compare the run spec with fresh Hugging Face tokenizer output.

    Prompt IDs are recomputed with ``apply_chat_template(tokenize=True)`` in one call, a
    different path from the builder's render-then-tokenize, so a doubled BOS or a lost special
    token shows up. Returns one line per problem; an empty list means T6 passes.
    """
    problems = []
    if spec.header["model"]["revision"] != model.revision:
        problems.append(f"model revision {spec.header['model']['revision']} != {model.revision}")
    if len(spec.queries) != len(queries):
        problems.append(f"{len(spec.queries)} records for {len(queries)} queries")
    for i, (record, q) in enumerate(zip(spec.queries, queries, strict=False)):
        expected = tok.apply_chat_template(
            model.messages(q.prompt),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            **model.template_kwargs,
        )
        if record["query_id"] != i or record["source_id"] != q.source_id:
            problems.append(f"query {i}: id {record['query_id']}/{record['source_id']}")
        elif record["prompt_ids"] != list(expected):
            problems.append(f"query {i} ({q.source_id}): prompt_ids differ from HF")
    for key, strings in (
        ("probe_prompts", cfg.probe_prompts),
        ("exit_suffixes", cfg.exit_suffixes),
    ):
        stored = spec.header[key]
        if [(e["name"], e["text"]) for e in stored] != [(s.name, s.text) for s in strings]:
            problems.append(f"{key}: names or texts differ from configs/runspec.yaml")
        for entry in stored:
            if entry["ids"] != encode(tok, entry["text"]):
                problems.append(f"{key} {entry['name']}: ids differ from HF")
    return problems
