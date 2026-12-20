"""Manifest schema v1 for every file set that crosses the tier boundary (docs/SPEC.md §6.1).

Each output directory holds a ``manifest.json`` next to its data files. Readers refuse a
manifest whose schema version, kind, or provenance differs from what they expect, or whose
listed files no longer match their recorded SHA-256 (ADR-0005).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edgeexit.paths import REPO_ROOT

SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"
KINDS = ("runspec", "quantized_model", "traces", "signals", "answers", "decisions", "measurements")

_COMMON = ("schema_version", "kind", "nanoinfer_commit", "created_at", "files", "inputs")
_MODEL_RUN = (
    "model_id",
    "model_revision",
    "precision",
    "lm_head_dtype",
    "checkpoint_sha256",
    "benchmark",
    "split",
    "seeds",
    "sampling",
    "device",
)
# Fields each kind must carry on top of _COMMON.
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "runspec": ("model_id", "model_revision", "benchmark", "split", "sources", "libraries"),
    # A quantized model, built by edgeexit.quant (SPEC §4.2); calibration is null when the
    # method needs none.
    "quantized_model": (
        "model_id",
        "model_revision",
        "precision",
        "lm_head_dtype",
        "checkpoint_sha256",
        "quantization",
        "calibration",
        "libraries",
    ),
    "traces": _MODEL_RUN,
    "signals": (*_MODEL_RUN, "extractors"),
    "answers": _MODEL_RUN,
    "decisions": (
        "model_id",
        "model_revision",
        "precision",
        "benchmark",
        "split",
        "seeds",
        "extractors",
    ),
    "measurements": _MODEL_RUN,
}
ALLOWED_FIELDS = frozenset(_COMMON).union(*REQUIRED_FIELDS.values())


class ManifestError(ValueError):
    """A manifest is malformed, or does not match what its reader expects."""


def repo_commit() -> str:
    """The repository's HEAD commit, with ``-dirty`` if the working tree has changes."""
    try:
        run = {"cwd": REPO_ROOT, "capture_output": True, "text": True, "check": True}
        commit = subprocess.run(["git", "rev-parse", "HEAD"], **run).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], **run).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_fields(manifest: Mapping[str, Any], *, skip: Iterable[str] = ()) -> None:
    kind = manifest.get("kind")
    if kind not in KINDS:
        raise ManifestError(f"unknown kind {kind!r}; expected one of {KINDS}")
    unknown = sorted(set(manifest) - ALLOWED_FIELDS)
    if unknown:
        raise ManifestError(f"unknown manifest fields: {unknown}")
    missing = [f for f in (*_COMMON, *REQUIRED_FIELDS[kind]) if f not in manifest]
    missing = [f for f in missing if f not in set(skip)]
    if missing:
        raise ManifestError(f"{kind} manifest is missing required fields: {missing}")


def new_manifest(kind: str, *, inputs: Sequence[Path] = (), **fields: Any) -> dict[str, Any]:
    """A manifest for ``kind``; ``files`` is filled in by ``write_manifest``.

    ``inputs`` are directories of upstream file sets; each is pinned by the SHA-256 of its
    manifest, so a downstream reader can tell when an upstream set was rewritten.
    """
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "nanoinfer_commit": repo_commit(),
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **fields,
    }
    manifest["inputs"] = [_input_entry(Path(p)) for p in inputs]
    _check_fields(manifest, skip=("files",))
    return manifest


def _input_entry(directory: Path) -> dict[str, str]:
    upstream = read_manifest(directory)
    return {
        "kind": upstream["kind"],
        "path": str(directory),
        "manifest_sha256": file_sha256(directory / MANIFEST_NAME),
    }


def write_manifest(
    directory: str | Path,
    manifest: Mapping[str, Any],
    *,
    files: Sequence[str],
    replace: bool = False,
) -> dict[str, Any]:
    """Hash ``files`` (relative to ``directory``) into the manifest and write it."""
    directory = Path(directory)
    path = directory / MANIFEST_NAME
    if path.exists() and not replace:
        raise ManifestError(f"{path} exists; pass replace=True to overwrite it")
    full = dict(manifest)
    full["files"] = {name: file_sha256(directory / name) for name in sorted(files)}
    _check_fields(full)
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(full, indent=2, ensure_ascii=False) + "\n")
    return full


def read_manifest(
    directory: str | Path,
    *,
    kind: str | None = None,
    expect: Mapping[str, Any] | None = None,
    verify_files: bool = True,
    verify_inputs: bool = False,
) -> dict[str, Any]:
    """Read ``directory``'s manifest and refuse any version, kind, or provenance mismatch."""
    directory = Path(directory)
    path = directory / MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text())
    except FileNotFoundError as e:
        raise ManifestError(f"no manifest at {path}") from e
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(
            f"{path}: schema_version {manifest.get('schema_version')!r}, "
            f"this reader supports {SCHEMA_VERSION}"
        )
    _check_fields(manifest)
    if kind is not None and manifest["kind"] != kind:
        raise ManifestError(f"{path}: kind {manifest['kind']!r}, expected {kind!r}")
    for key, want in (expect or {}).items():
        if manifest.get(key) != want:
            raise ManifestError(f"{path}: {key} is {manifest.get(key)!r}, expected {want!r}")
    if verify_files:
        for name, digest in manifest["files"].items():
            file = directory / name
            if not file.exists():
                raise ManifestError(f"{path}: listed file {name} is missing")
            if file_sha256(file) != digest:
                raise ManifestError(f"{path}: sha256 of {name} does not match the manifest")
    if verify_inputs:
        for entry in manifest["inputs"]:
            upstream = Path(entry["path"]) / MANIFEST_NAME
            if not upstream.exists() or file_sha256(upstream) != entry["manifest_sha256"]:
                raise ManifestError(f"{path}: input {entry['path']} changed since this was made")
    return manifest
