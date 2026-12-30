"""What every grading run writes: records and ``results.json`` in a new run directory."""

from __future__ import annotations

import importlib.metadata
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from edgeexit.manifest import MANIFEST_NAME, file_sha256, repo_commit

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

LIBRARIES = ("math-verify", "latex2sympy2-extended", "sympy", "transformers", "tokenizers")


def load_tokenizer(model_id: str, revision: str) -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, revision=revision)


def input_record(directory: Path) -> dict[str, str]:
    """An upstream directory, pinned by the SHA-256 of its manifest."""
    return {"path": str(directory), "manifest_sha256": file_sha256(directory / MANIFEST_NAME)}


def write_run(
    root: Path,
    prefix: str,
    kind: str,
    records: Sequence[Mapping[str, Any]],
    *,
    command: str,
    made_from: Mapping[str, Any],
    inputs: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> Path:
    """Write ``<kind>.jsonl`` and ``results.json`` into ``root/<run-id>``, and return that.

    ``made_from`` is the manifest of what was graded; ``inputs`` names the upstream directories.
    """
    commit = repo_commit()
    run_id = f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}"
    out = root / run_id
    out.mkdir(parents=True)
    data = out / f"{kind}.jsonl"
    with open(data, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    fields = ("model_id", "model_revision", "benchmark", "split", "precision", "sampling")
    results = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nanoinfer_commit": commit,
        "command": command,
        **{field: made_from[field] for field in fields},
        **inputs,
        f"{kind}_sha256": file_sha256(data),
        "libraries": {lib: importlib.metadata.version(lib) for lib in LIBRARIES},
        "summary": summary,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"results: {out / 'results.json'}")
    return out
