"""What the fidelity checks share (docs/SPEC.md §8): both levels, and the steps around them.

Each method's check is a module of its own, which runs the method's reference code. Offline only:
nothing here runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from edgeexit.analysis.accuracy import read_run
from edgeexit.analysis.curves import read_lines, traces_pin, upstream
from edgeexit.manifest import MANIFEST_NAME, ManifestError, file_sha256, read_manifest, repo_commit

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase

# What the check is about (SPEC §8).
SETUP = {
    "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "precision": "bf16",
    "benchmark": "math500",
}
TRACES = 100

# Signal level: prefixes with identical token IDs, run by the reference in BF16 and in FP32. The
# tolerances follow the golden files' rule (SPEC §6.8): a factor times the reference's own BF16 gap.
PREFIX_QUERIES = 30
MIN_PREFIXES = 30
PREFIXES_PER_QUERY = 2
MAX_PREFIX_TOKENS = 4096  # FP32 runs on the CPU.
TOLERANCE_SAFETY = 4.0
# Outcome level.
REDUCTION_POINTS = 5.0
BOOTSTRAP_SAMPLES = 10_000


def check_checkout(code: Path, repo: str, commit: str) -> None:
    """Refuses anything but an unchanged checkout of the reference code at the pinned commit."""
    run = {"cwd": code, "capture_output": True, "text": True, "check": True}
    head = subprocess.run(["git", "rev-parse", "HEAD"], **run).stdout.strip()
    changed = subprocess.run(["git", "status", "--porcelain", "-uno"], **run).stdout.strip()
    if head != commit or changed:
        raise ValueError(f"{code} is not an unchanged checkout of {repo} at {commit}")


def byte_ends(tok: PreTrainedTokenizerBase, ids: Sequence[int]) -> list[int]:
    """How many bytes of the decoded text there are up to and with each token."""
    # Of a byte-level token that is not an added one, every character of its name is one byte. A
    # special token is left out of the text.
    added, special = _added(tok), set(tok.all_special_ids)
    sizes = [
        0 if i in special else len(t.encode()) if i in added else len(t)
        for i, t in _pieces(tok, ids)
    ]
    return list(itertools.accumulate(sizes))


def _added(tok: PreTrainedTokenizerBase) -> set[int]:
    return set(tok.get_added_vocab().values())


def _pieces(tok: PreTrainedTokenizerBase, ids: Sequence[int]) -> Iterator[tuple[int, str]]:
    return zip(ids, tok.convert_ids_to_tokens(list(ids)), strict=True)


def new_cache() -> Any:
    from transformers import DynamicCache

    class Cache(DynamicCache):
        def crop(self, length: int) -> None:
            """Also takes the length to keep, as the Transformers the reference was written for."""
            drop = length if length < 0 else length - self.get_seq_length()
            if drop < 0:
                super().crop(drop)

    return Cache()


class Prefixes:
    """A model after growing prefixes of one trace, which share a KV cache."""

    def __init__(self, model: Any):
        self.model = model
        self.cache, self.held = new_cache(), []  # The tokens in the cache.

    def logits(self, ids: Sequence[int]) -> torch.Tensor:
        """Those of the token after ``ids``, in FP32."""
        import torch

        same = len(self.held) if list(ids[: len(self.held)]) == self.held else 0
        same = min(same, len(ids) - 1)
        while same < min(len(self.held), len(ids) - 1) and self.held[same] == ids[same]:
            same += 1
        self.cache.crop(same)
        with torch.inference_mode():
            for start in range(same, len(ids), 1024):
                part = torch.tensor([ids[start : start + 1024]], device=self.model.device)
                out = self.model(part, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.held = list(ids)
        return out.logits[0, -1].float()


def choose_prefixes(
    positions: Sequence[int], prompt_tokens: int, count: int = PREFIXES_PER_QUERY
) -> list[int]:
    """Up to ``count`` checkpoints of a trace, spread over those short enough."""
    fit = [p for p in positions if prompt_tokens + p <= MAX_PREFIX_TOKENS]
    n = min(count, len(fit))
    return [fit[(2 * i + 1) * len(fit) // (2 * n)] for i in range(n)]


def signal_level(prefixes: Sequence[Mapping[str, Any]], unit: str) -> dict[str, Any]:
    """Our value against the reference on identical token IDs."""
    if len(prefixes) < MIN_PREFIXES:
        raise ValueError(
            f"SPEC §8 asks for at least {MIN_PREFIXES} prefixes, and there are {len(prefixes)}"
        )
    gaps = [abs(p["reference_bf16"] - p["reference_fp32"]) for p in prefixes]
    errors = [abs(p["nanoinfer"] - p["reference_fp32"]) for p in prefixes]
    max_tolerance = TOLERANCE_SAFETY * max(gaps)
    mean_tolerance = TOLERANCE_SAFETY * statistics.fmean(gaps)
    return {
        "prefixes": len(prefixes),
        "unit": unit,
        "max_error": max(errors),
        "max_tolerance": max_tolerance,
        "mean_error": statistics.fmean(errors),
        "mean_tolerance": mean_tolerance,
        "passed": max(errors) <= max_tolerance and statistics.fmean(errors) <= mean_tolerance,
    }


class Outcome(NamedTuple):
    """How one trace ends on one side."""

    tokens: int  # Reasoning tokens kept.
    correct: bool


def outcome_level(
    reference: Sequence[Outcome], ours: Sequence[Outcome], full_tokens: Sequence[int]
) -> dict[str, Any]:
    """Both sides on the same traces, in the same order."""
    total = sum(full_tokens)
    reduction = [100 * (1 - sum(o.tokens for o in side) / total) for side in (reference, ours)]
    right = np.array([o.correct for o in reference], dtype=float)
    rng = np.random.default_rng(0)
    means = right[rng.integers(0, len(right), (BOOTSTRAP_SAMPLES, len(right)))].mean(axis=1)
    low, high = (100 * float(v) for v in np.percentile(means, [2.5, 97.5]))
    accuracy = 100 * statistics.fmean(o.correct for o in ours)
    return {
        "traces": len(right),
        "reduction_reference": reduction[0],
        "reduction": reduction[1],
        "accuracy_reference": 100 * float(right.mean()),
        "accuracy_reference_ci95": [low, high],
        "accuracy": accuracy,
        "passed": abs(reduction[1] - reduction[0]) <= REDUCTION_POINTS and low <= accuracy <= high,
    }


def write_lines(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def input_dir(manifest: Mapping[str, Any], kind: str) -> Path:
    """The upstream directory of this kind, which must be the one that was pinned."""
    pin = next(i for i in manifest["inputs"] if i["kind"] == kind)
    upstream(pin, kind)
    return Path(pin["path"])


def driver_version() -> str:
    query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "--id=0"]
    return subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip()


class Exits(NamedTuple):
    """The exits of one config on every trace of a reference run: where, or None for none."""

    params: dict[str, Any]
    exit_suffix_id: int
    reference: dict[int, int | None]  # By query_id.
    ours: dict[int, int | None]
    extractor: str = ""
    gated: bool = True  # Whether the check must pass on it, or only reports it.


# Where the reference exits on one record of reference.jsonl under one record of configs.jsonl, in
# output tokens, or None.
Decide = Callable[[Mapping[str, Any], Mapping[str, Any]], int | None]


def read_exits(decide: Decide, run: Path, decisions: Path) -> list[Exits]:
    results = json.loads((run / "results.json").read_text())
    for name, sha in results["files"].items():
        if file_sha256(run / name) != sha:
            raise ManifestError(f"{run / name} is not the file its results.json describes")
    manifest = read_manifest(decisions, kind="decisions")
    if manifest["inputs"][0]["manifest_sha256"] != results["signals"]["manifest_sha256"]:
        raise ManifestError(f"{decisions} decides on other signals than {run} compares")
    traces = {t["query_id"]: t for t in read_lines(run / "reference.jsonl")}
    decided = read_lines(decisions / "decisions.jsonl")
    out = []
    for c in read_lines(decisions / "configs.jsonl"):
        ours = {d["query_id"]: d["exit_pos"] for d in decided if d["config"] == c["config"]}
        theirs = {q: decide(t, c) for q, t in traces.items()}
        ours = {q: ours[q] for q in traces}
        out.append(Exits(c["params"], c["exit_suffix_id"], theirs, ours, c["extractor"]))
    return out


def outcomes(run: Path, exits: Sequence[Exits], grades: Path, labels: Path) -> list[dict[str, Any]]:
    """The outcome level of each config. Refuses fewer traces than SPEC §8 asks for, or results of
    other traces."""
    if any(len(e.reference) < TRACES for e in exits):
        raise ValueError(f"SPEC §8 asks for {TRACES} traces")
    traces_sha = json.loads((run / "results.json").read_text())["traces_manifest_sha256"]
    graded_run, labels_run = read_run(grades), read_run(labels, "labels")
    if [t["manifest_sha256"] for t in graded_run["traces"]] != [traces_sha]:
        raise ManifestError(
            f"{grades} does not grade the traces that {run} compares, and only them"
        )
    if traces_pin(upstream(labels_run["answers"], "answers")) != traces_sha:
        raise ManifestError(f"{labels} grades exit answers of other traces than {run} compares")
    full = {g["query_id"]: g["correct"] for g in graded_run["grades"]}
    graded = {
        (x["query_id"], x["position"], x["exit_suffix_id"]): x["correct"]
        for x in labels_run["labels"]
    }
    length = {t["query_id"]: t["last_exit_pos"] for t in read_lines(run / "reference.jsonl")}

    def ends(side: Mapping[int, int | None], suffix: int) -> list[Outcome]:
        return [
            Outcome(length[q], full[q]) if p is None else Outcome(p, graded[q, p, suffix])
            for q, p in side.items()
        ]

    return [
        {"extractor": e.extractor, "params": e.params}
        | outcome_level(
            ends(e.reference, e.exit_suffix_id),
            ends(e.ours, e.exit_suffix_id),
            [length[q] for q in e.reference],
        )
        for e in exits
    ]


class Check(NamedTuple):
    """One method's check, as its command line runs it."""

    module: str
    doc: str
    repo: str
    # (code, signals, queries, root, command) -> the new run directory.
    run_reference: Callable[[Path, Path, int, Path, str], Path]
    root: Path
    # (code, run, decisions) -> every config's exits.
    read_exits: Callable[[Path, Path, Path], list[Exits]]
    # (run, exits, grades, labels) -> both levels, with "passed".
    report: Callable[[Path, list[Exits], Path, Path], dict[str, Any]]


def main(check: Check, argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=f"python -m {check.module}",
        description=check.doc,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="step", required=True)
    steps = {n: sub.add_parser(n) for n in ("reference", "requests", "report")}
    for p in steps.values():
        p.add_argument("--code", type=Path, required=True, help=f"checkout of {check.repo}")
    steps["reference"].add_argument("--signals", type=Path, required=True)
    steps["reference"].add_argument("--queries", type=int, default=TRACES, help="the first ones")
    steps["reference"].add_argument("--out", type=Path, default=check.root)
    for name in ("requests", "report"):
        steps[name].add_argument("--run", type=Path, required=True, help="from `reference`")
        steps[name].add_argument("--decisions", type=Path, required=True)
    steps["requests"].add_argument("--out", type=Path, required=True, help="JSONL file to write")
    steps["report"].add_argument("--grades", type=Path, required=True)
    steps["report"].add_argument("--labels", type=Path, required=True)
    args = parser.parse_args(argv)
    command = f"python -m {check.module} " + " ".join(argv or sys.argv[1:])

    if args.step == "reference":
        print(check.run_reference(args.code, args.signals, args.queries, args.out, command))
        return 0
    exits = check.read_exits(args.code, args.run, args.decisions)
    if args.step == "requests":
        wanted = {
            (q, p, e.exit_suffix_id)
            for e in exits
            for side in (e.reference, e.ours)
            for q, p in side.items()
            if p is not None
        }
        fields = ("query_id", "position", "exit_suffix_id")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_lines(args.out, [dict(zip(fields, w, strict=True)) for w in sorted(wanted)])
        print(f"{len(wanted)} exit answers to generate: {args.out}")
        return 0
    result: dict[str, Any] = {"command": command, "nanoinfer_commit": repo_commit()}
    result["numpy"] = np.__version__
    result["inputs"] = {
        str(path): file_sha256(path)
        for path in (
            args.run / "results.json",
            args.decisions / MANIFEST_NAME,
            args.grades / "results.json",
            args.labels / "results.json",
        )
    }
    result |= check.report(args.run, exits, args.grades, args.labels)
    (args.run / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def results(
    out: Path,
    command: str,
    commit: str,
    reference_commit: str,
    signals: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """results.json of a reference run, whose data files are written. ``commit`` is ours when the
    run started."""
    import torch
    import transformers

    return {
        "run_id": out.name,
        "nanoinfer_commit": commit,
        "command": command,
        "reference_commit": reference_commit,
        **{f: manifest[f] for f in (*SETUP, "model_revision", "split", "seeds")},
        "traces_manifest_sha256": traces_pin(manifest),
        "device": {
            "name": torch.cuda.get_device_name(0),
            "driver": driver_version(),
            "cuda": torch.version.cuda,
            "fp32": "cpu",
        },
        "signals": {"path": str(signals), "manifest_sha256": file_sha256(signals / MANIFEST_NAME)},
        "libraries": {"torch": torch.__version__, "transformers": transformers.__version__},
        "files": {n: file_sha256(out / n) for n in ("reference.jsonl", "prefixes.jsonl")},
    }


def load_model(manifest: Mapping[str, Any], dtype: Any, device: str) -> Any:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        manifest["model_id"], dtype=dtype, revision=manifest["model_revision"]
    )
    return model.to(device).eval()
