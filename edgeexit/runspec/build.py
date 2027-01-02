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

from edgeexit.manifest import (
    MANIFEST_NAME,
    ManifestError,
    new_manifest,
    read_manifest,
    write_manifest,
)
from edgeexit.runspec.benchmarks import Query
from edgeexit.runspec.config import (
    BenchmarkConfig,
    InsertedString,
    ModelConfig,
    RunSpecConfig,
    StopStrings,
)
from edgeexit.runspec.patterns import (
    TokenTable,
    brace_tokens,
    cue_patterns,
    emitted_texts,
    encode,
    stop_table,
    string_alternatives,
    tokens_containing,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

HEADER_FILE = "runspec.json"
QUERIES_FILE = "queries.jsonl"
THINK_OPEN = "<think>\n"
# Absent in run specs from before issues #25 and #27.
ADDED_FIELDS = ("brace_tokens", "stop_strings")
MAX_QUERY_ID = 2**32 - 1  # query_id is the u32 counter word of the Philox key (SPEC §4.3)


@dataclass(frozen=True)
class RunSpecInputs:
    """Everything a run spec is built from, and checked against."""

    tok: PreTrainedTokenizerBase
    model: ModelConfig
    bench: BenchmarkConfig
    cfg: RunSpecConfig
    queries: Sequence[Query]
    eos_ids: Sequence[int]
    variant: InsertedString | None = None  # Text that ends every prompt (config prompt_variants).

    def sources(self) -> list[dict[str, Any]]:
        """The pinned Hub sources, for the manifest."""
        return [
            {"name": "tokenizer", "repo": self.model.model_id, "revision": self.model.revision},
            {
                "name": self.bench.name,
                "repo": self.bench.repo,
                "revision": self.bench.revision,
                "files": self.bench.files,
            },
        ]

    def rendered_prompt(self, query: Query) -> str:
        prompt = self.tok.apply_chat_template(
            self.model.messages(query.prompt),
            tokenize=False,
            add_generation_prompt=True,
            **self.model.template_kwargs,
        )
        if self.variant is None:
            return prompt
        # The template may have opened the think block already.
        return prompt.removesuffix(THINK_OPEN) + self.variant.text

    def prompt_ids(self, query: Query) -> list[int]:
        """HF's own path: render the chat template and tokenize it in one call.

        A prompt variant is no part of the template, so its prompt is tokenized after rendering.
        """
        if self.variant is not None:
            return encode(self.tok, self.rendered_prompt(query))
        return list(
            self.tok.apply_chat_template(
                self.model.messages(query.prompt),
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                **self.model.template_kwargs,
            )
        )


@dataclass
class RunSpec:
    header: dict[str, Any]
    queries: list[dict[str, Any]]

    @property
    def model(self) -> dict[str, Any]:
        return self.header["model"]

    @property
    def benchmark(self) -> dict[str, Any]:
        return self.header["benchmark"]


def _tokenized(
    tok: PreTrainedTokenizerBase, strings: Sequence[InsertedString]
) -> list[dict[str, Any]]:
    """Inserted strings with their IDs; ``variant`` is the index used in side-branch IDs."""
    return [
        {
            "variant": k,
            "name": s.name,
            "text": s.text,
            "source": s.source,
            "ids": encode(tok, s.text),
        }
        for k, s in enumerate(strings)
    ]


def _stop_strings(emitted: Sequence[str], s: StopStrings) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": s.name, "strings": s.strings, "source": s.source}
    if s.case_sensitive:
        return entry | stop_table(emitted, s.strings)
    lowered = [text.lower() for text in emitted]
    return entry | {"case_sensitive": False} | stop_table(lowered, s.strings)


def build_runspec(inputs: RunSpecInputs) -> RunSpec:
    tok, model, bench, cfg = inputs.tok, inputs.model, inputs.bench, inputs.cfg
    if len(inputs.queries) > MAX_QUERY_ID + 1:
        raise ValueError(f"{len(inputs.queries)} queries do not fit a u32 query_id")
    table = TokenTable.of(tok)
    emitted = emitted_texts(tok, table)
    header = {
        "query_count": len(inputs.queries),
        "model": {
            "name": model.name,
            "model_id": model.model_id,
            "revision": model.revision,
            "system_prompt": model.system_prompt,
            "template_kwargs": model.template_kwargs,
            "reasoning": model.reasoning,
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
        "eos_ids": list(inputs.eos_ids),
        "think_end_ids": string_alternatives(tok, cfg.think_end),
        "step_boundary_ids": tokens_containing(table, cfg.step_boundary),
        "brace_tokens": brace_tokens(table),
        "stop_strings": [_stop_strings(emitted, s) for s in cfg.stop_strings],
        "cue_ids": {c.name: cue_patterns(tok, table, c) for c in cfg.cues},
        "cue_sets": cfg.cue_sets,
        "probe_prompts": _tokenized(tok, cfg.probe_prompts),
        "exit_suffixes": _tokenized(tok, cfg.exit_suffixes),
        "answer_delimiters": [
            {"name": s.name, "text": s.text, "alternatives": string_alternatives(tok, s.text)}
            for s in cfg.answer_delimiters
        ],
        "sampling": {"main": model.sampling.as_dict()}
        | {name: kind.sampling.as_dict() for name, kind in cfg.branch_kinds.items()},
        "branch_kind_codes": {name: kind.code for name, kind in cfg.branch_kinds.items()},
    }
    if inputs.variant is not None:
        v = inputs.variant
        header["prompt_variant"] = {"name": v.name, "text": v.text, "source": v.source}
    records = [
        {
            "query_id": i,
            "source_id": q.source_id,
            "prompt_ids": inputs.prompt_ids(q),
            "gold_answer": q.gold_answer,
            "meta": q.meta,
        }
        for i, q in enumerate(inputs.queries)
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
    if (out / MANIFEST_NAME).exists() and not replace:
        raise ManifestError(f"{out / MANIFEST_NAME} exists; pass replace=True to overwrite it")
    manifest = new_manifest(
        "runspec",
        model_id=spec.model["model_id"],
        model_revision=spec.model["revision"],
        benchmark=spec.benchmark["name"],
        split=spec.benchmark["split"],
        sources=list(sources),
        libraries=_versions("transformers", "tokenizers"),
    )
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


def _as_json(value: Any) -> Any:
    return json.loads(json.dumps(value))


def check_runspec(spec: RunSpec, inputs: RunSpecInputs) -> list[str]:
    """T6 (SPEC §9): check a run spec against fresh Hugging Face tokenizer output.

    Two checks:
    - Every field of the run spec equals a fresh build from ``inputs``: prompt IDs from HF's
      ``apply_chat_template(tokenize=True)``, and every global ID set (``think_end_ids``, cues,
      step boundaries, delimiters, inserted strings, EOS). This catches a run spec that drifted
      from the pinned tokenizer or the configs, or was corrupted on the way to disk.
    - Each record's ``prompt_ids`` decode back to exactly the rendered chat-template text, so
      tokenization lost or added nothing (for example a doubled BOS).

    A field that the run spec is too old to have (``ADDED_FIELDS``) is no problem, nor are
    ``stop_strings`` that were appended since.
    Both use HF's own tokenizer and template, so T6 cannot catch a bug inside HF itself.
    Returns one line per problem; an empty list means T6 passes.
    """
    problems = []
    fresh = build_runspec(inputs)
    for key in sorted(set(spec.header) | set(fresh.header)):
        if key in ADDED_FIELDS and key not in spec.header:
            continue
        want = fresh.header.get(key)
        if key == "stop_strings" and spec.header[key]:
            want = want[: len(spec.header[key])]
        if _as_json(spec.header.get(key)) != _as_json(want):
            problems.append(f"runspec.json {key} differs from a fresh build")
    if len(spec.queries) != len(fresh.queries):
        problems.append(f"{len(spec.queries)} records, expected {len(fresh.queries)}")
    for i, (record, want, query) in enumerate(
        zip(spec.queries, fresh.queries, inputs.queries, strict=False)
    ):
        for field in ("query_id", "source_id", "gold_answer", "meta"):
            if _as_json(record.get(field)) != _as_json(want[field]):
                problems.append(f"query {i}: {field} differs from a fresh build")
        if record["prompt_ids"] != want["prompt_ids"]:
            problems.append(f"query {i} ({query.source_id}): prompt_ids differ from HF")
        decoded = inputs.tok.decode(
            record["prompt_ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if decoded != inputs.rendered_prompt(query):
            problems.append(
                f"query {i} ({query.source_id}): prompt_ids do not decode to the prompt"
            )
    return problems
