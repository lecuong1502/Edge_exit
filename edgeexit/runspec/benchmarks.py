"""Read benchmark queries from their source files (configs/benchmarks.yaml)."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from edgeexit.runspec.config import BenchmarkConfig

GPQA_LETTERS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class Query:
    source_id: str  # the query's ID in the source dataset
    prompt: str  # the rendered user prompt
    gold_answer: str  # for grading only; the engine never reads it
    meta: dict[str, Any] = field(default_factory=dict)


def fetch(bench: BenchmarkConfig) -> list[Path]:
    """Download the benchmark's pinned files into the Hugging Face cache."""
    from huggingface_hub import hf_hub_download

    return [
        Path(hf_hub_download(bench.repo, f, repo_type="dataset", revision=bench.revision))
        for f in bench.files
    ]


def read_queries(bench: BenchmarkConfig, files: Sequence[Path]) -> list[Query]:
    """Queries in source order; ``files`` are the local copies of ``bench.files``."""
    return _READERS[bench.format](bench, [Path(f) for f in files])


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _math500(bench: BenchmarkConfig, files: list[Path]) -> list[Query]:
    return [
        Query(
            source_id=r["unique_id"],
            prompt=bench.render(problem=r["problem"]),
            gold_answer=r["answer"],
            meta={"subject": r["subject"], "level": r["level"]},
        )
        for f in files
        for r in _jsonl(f)
    ]


def _gsm8k(bench: BenchmarkConfig, files: list[Path]) -> list[Query]:
    import pyarrow.parquet as pq

    rows = [r for f in files for r in pq.read_table(f).to_pylist()]
    return [
        Query(
            source_id=f"{bench.split}-{i:04d}",
            prompt=bench.render(problem=r["question"]),
            gold_answer=r["answer"].split("####")[-1].strip().replace(",", ""),
        )
        for i, r in enumerate(rows)
    ]


def _aime(bench: BenchmarkConfig, files: list[Path]) -> list[Query]:
    queries = []
    for f in files:
        part = f.stem.split("-")[-1]  # aime2025-I.jsonl -> I
        for n, r in enumerate(_jsonl(f), start=1):
            queries.append(
                Query(
                    source_id=f"2025-{part}-{n:02d}",
                    prompt=bench.render(problem=r["question"]),
                    gold_answer=str(r["answer"]),
                )
            )
    return queries


def _gpqa_order(seed: int, record_id: str) -> list[int]:
    """Seeded order of [correct, incorrect 1, incorrect 2, incorrect 3] for one question."""
    digest = hashlib.sha256(f"gpqa:{seed}:{record_id}".encode()).digest()
    order = [0, 1, 2, 3]
    random.Random(int.from_bytes(digest[:8], "little")).shuffle(order)
    return order


def _gpqa(bench: BenchmarkConfig, files: list[Path]) -> list[Query]:
    if bench.choice_seed is None:
        raise ValueError(f"{bench.name} needs a choice_seed")
    queries = []
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                answers = [r["Correct Answer"]] + [r[f"Incorrect Answer {k}"] for k in (1, 2, 3)]
                answers = [a.strip() for a in answers]
                order = _gpqa_order(bench.choice_seed, r["Record ID"])
                choices = dict(zip(GPQA_LETTERS, (answers[k] for k in order), strict=True))
                gold = GPQA_LETTERS[order.index(0)]
                queries.append(
                    Query(
                        source_id=r["Record ID"],
                        prompt=bench.render(question=r["Question"].strip(), **choices),
                        gold_answer=gold,
                        meta={"choices": choices},
                    )
                )
    return queries


_READERS: dict[str, Callable[[BenchmarkConfig, list[Path]], list[Query]]] = {
    "math500": _math500,
    "gsm8k": _gsm8k,
    "aime": _aime,
    "gpqa": _gpqa,
}
