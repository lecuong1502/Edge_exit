"""Token windows for calibration and for the perplexity check (configs/quant.yaml).

The functions here take texts and an ``encode`` function (text -> token IDs), so they can be
tested without a model; ``fetch`` and the ``read_*`` functions get the pinned files.
"""

from __future__ import annotations

import gzip
import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from edgeexit.quant.config import Source

Encode = Callable[[str], list[int]]


def fetch(source: Source) -> Path:
    """Download the source's pinned file into the Hugging Face cache."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(source.repo, source.file, repo_type="dataset", revision=source.revision)
    )


def read_c4(path: Path) -> list[str]:
    """The ``text`` of each document of a C4 shard (gzipped JSON lines), in file order."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def read_parquet_rows(path: Path, columns: Sequence[str]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=list(columns)).to_pylist()


def calibration_windows(
    texts: Sequence[str], encode: Encode, *, samples: int, seq_len: int, seed: int
) -> list[list[int]]:
    """``samples`` windows of ``seq_len`` tokens, each at a random place in a random document.

    As the GPTQ paper draws its C4 calibration set: a document shorter than ``seq_len + 1``
    tokens is drawn again. Only documents of more than ``seq_len`` UTF-8 bytes are candidates,
    since a byte-level BPE token covers at least one byte; that changes no window's odds.
    """
    candidates = [t for t in texts if len(t.encode("utf-8")) > seq_len]
    rng = random.Random(seed)
    windows: list[list[int]] = []
    draws = 0
    while len(windows) < samples:
        if not candidates or draws > 1000 * samples:
            raise ValueError(f"too few documents of more than {seq_len} tokens")
        draws += 1
        ids = encode(candidates[rng.randrange(len(candidates))])
        if len(ids) <= seq_len:
            continue
        start = rng.randrange(len(ids) - seq_len)
        windows.append(ids[start : start + seq_len])
    return windows


def windows(ids: Sequence[int], seq_len: int, limit: int | None = None) -> list[list[int]]:
    """The non-overlapping windows of ``seq_len`` tokens from the start; a short tail is dropped."""
    out = [list(ids[i : i + seq_len]) for i in range(0, len(ids) - seq_len + 1, seq_len)]
    return out if limit is None else out[:limit]


def wikitext_ids(rows: Iterable[Mapping[str, Any]], encode: Encode) -> list[int]:
    """The split's lines joined with blank lines, as the usual WikiText-2 perplexity check does."""
    return encode("\n\n".join(r["text"] for r in rows))


def _normalized(text: str) -> str:
    return " ".join(text.split())


def reasoning_documents(
    rows: Iterable[Mapping[str, Any]], exclude_prompts: Sequence[str]
) -> Iterable[str]:
    """Each problem, a blank line, and its first complete, verified-correct generation.

    Problems that appear in any of ``exclude_prompts`` (the benchmark queries' prompts, compared
    with whitespace normalized) are skipped, as are problems with no such generation.
    """
    excluded = [_normalized(p) for p in exclude_prompts]
    for r in rows:
        problem = _normalized(r["problem"])
        if any(problem in prompt for prompt in excluded):
            continue
        for gen, complete, correct in zip(
            r["generations"],
            r["is_reasoning_complete"] or [],
            r["correctness_math_verify"] or [],
            strict=False,
        ):
            if complete and correct:
                yield f"{r['problem']}\n\n{gen}"
                break


def document_ids(documents: Iterable[str], encode: Encode, tokens: int) -> list[int]:
    """Documents encoded one by one, each followed by a blank line, until ``tokens`` are read."""
    ids: list[int] = []
    for doc in documents:
        if len(ids) >= tokens:
            break
        ids += encode(doc + "\n\n")
    if len(ids) < tokens:
        raise ValueError(f"the documents hold {len(ids)} tokens, fewer than {tokens}")
    return ids
