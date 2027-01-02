"""Fidelity check of EAT against its reference code (docs/SPEC.md §8, issue #26).

EAT: X. Wang, J. McInerney, L. Wang, N. Kallus. Entropy After </Think> for Reasoning Model Early
Exiting. arXiv:2509.26522. Reference code: xidulu/EAT at ``REFERENCE_COMMIT``. It has no license
file, so nothing of it is in this repository: give a checkout of your own with ``--code``.

    uv run --group ml python -m edgeexit.fidelity.eat reference --code DIR --signals DIR
    uv run python -m edgeexit.fidelity.eat requests --code DIR --run RUN --decisions DIR --out FILE
    uv run python -m edgeexit.fidelity.eat report --code DIR --run RUN --decisions DIR \\
        --grades data/grades/RUN --labels data/labels/RUN

``reference`` runs the reference signal on the stored traces that the signals were made from, into a
new run directory ``data/fidelity/eat/<run-id>/``. ``requests`` lists the exits of both sides, for
``nanoinfer answers --requests``; the decisions are those of ``edgeexit-replay`` with
``configs/sweeps/eat_fidelity.json``. ``report`` writes both levels of the check to ``report.json``
in the run directory.

The reference's functions for the entropy and for the exit are called as they are. Its script around
them is not importable, so ``reference_lines()`` and ``reference_signal()`` do what it does: split
the reasoning at blank lines, and run each prefix on one growing KV cache. What differs:
- the model is in BF16, as SPEC §8 asks; the script loads FP32, which does not fit 6 GB;
- one sample of one token instead of 20 of 4: the first token's entropy, which the early exit reads,
  does not depend on what is sampled. The script also leaves out a sample that ends within 4
  tokens, and then keeps its tokens in the cache of the next ones; we do not repeat that;
- a trace without any line of reasoning never exits, where the script would fail;
- we fill the cache ourselves; the script does so with a call whose result EAT does not use;
- we add the BOS token, as the model's tokenizer_config.json asks: Transformers 5 no longer does.

Offline only: this module never runs on a measured path (ADR-0002). The stopping rule it runs is the
reference's, to compare with ours, which stays in ``exitrules`` (ADR-0004).
"""

from __future__ import annotations

import argparse
import importlib
import itertools
import json
import statistics
import subprocess
import sys
import types
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from edgeexit.analysis.accuracy import read_run
from edgeexit.analysis.curves import read_lines, traces_pin, upstream
from edgeexit.manifest import MANIFEST_NAME, ManifestError, file_sha256, read_manifest, repo_commit
from edgeexit.paths import CONFIG_DIR, DATA_DIR
from edgeexit.runspec.build import RunSpec, read_runspec

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

REFERENCE_COMMIT = "93a46f7a8b3d401511389e8a10dc117aa7f9c287"
FIDELITY_ROOT = DATA_DIR / "fidelity" / "eat"
EXTRACTOR = "eat@1"
SWEEP = CONFIG_DIR / "sweeps" / "eat_fidelity.json"
# What the check is about (SPEC §8).
SETUP = {
    "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "precision": "bf16",
    "benchmark": "math500",
}
TRACES = 100
# What the script appends to a prefix (--include_final_answer_str).
REFERENCE_SUFFIX = "\n</think>\nFinal answer: "

# Signal level: prefixes with identical token IDs, run by the reference in BF16 and in FP32. The
# tolerances follow the golden files' rule (SPEC §6.8): a factor times the reference's own BF16 gap.
PREFIX_QUERIES = 30
PREFIXES_PER_QUERY = 2
MAX_PREFIX_TOKENS = 4096  # FP32 runs on the CPU.
TOLERANCE_SAFETY = 4.0
# Outcome level.
REDUCTION_POINTS = 5.0
BOOTSTRAP_SAMPLES = 10_000


class Line(NamedTuple):
    """One line of reasoning at which the reference computes EAT."""

    text: str  # The reasoning up to its end, without the blank line that ends it.
    position: int  # The output tokens up to and with that blank line.


def load_reference(code: Path) -> tuple[Any, Any]:
    """The reference's ``generation_utils`` and ``early_stopping_utils``, at the pinned commit."""
    run = {"cwd": code, "capture_output": True, "text": True, "check": True}
    head = subprocess.run(["git", "rev-parse", "HEAD"], **run).stdout.strip()
    changed = subprocess.run(["git", "status", "--porcelain", "-uno"], **run).stdout.strip()
    if head != REFERENCE_COMMIT or changed:
        raise ValueError(f"{code} is not an unchanged checkout of xidulu/EAT at {REFERENCE_COMMIT}")
    return import_reference(code)


def import_reference(code: Path) -> tuple[Any, Any]:
    # It imports vLLM for its rollouts only, which we do not run.
    sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=None))
    sys.path.insert(0, str(code))
    try:
        names = ("generation_utils", "early_stopping_utils")
        generation, early_stopping = (importlib.import_module(n) for n in names)
    finally:
        sys.path.remove(str(code))
    return generation, early_stopping


def reference_lines(
    tok: PreTrainedTokenizerBase, prompt_ids: Sequence[int], output_ids: Sequence[int]
) -> list[Line]:
    """The reference's checkpoints of one trace, whose ``output_ids`` end before ``</think>``.

    The reference leaves out empty lines, drops single newlines from the first and the last line,
    and computes EAT after the last line too, which no blank
    line ends. ``Line.text`` starts at the prompt, without its BOS token.
    """
    response = tok.decode([*prompt_ids, *output_ids], skip_special_tokens=True)
    header, sep, reasoning = response.partition("<think>")
    if not sep:
        raise ValueError("the prompt does not open the think block")
    header += "<think>\n"
    # Of a byte-level token that is not an added one, every character of its name is one byte.
    sizes = [len(t.encode()) if i in _added(tok) else len(t) for i, t in _pieces(tok, output_ids)]
    ends = list(itertools.accumulate(sizes))
    in_prompt = len(reasoning.encode()) - (ends[-1] if ends else 0)
    if in_prompt != len("\n") and not reasoning.endswith("\ufffd"):  # A character cut in half.
        raise ValueError("the output's text does not have the length of its tokens")

    segments = reasoning.split("\n\n")
    clean = [
        s.replace("\n", "") if i in (0, len(segments) - 1) else s for i, s in enumerate(segments)
    ]
    lines, offset, position = [], -len("\n"), 0
    for i, segment in enumerate(segments):
        offset += len(segment.encode()) + len("\n\n")
        while position < len(ends) and (position == 0 or ends[position - 1] < offset):
            position += 1
        if clean[i]:
            lines.append(Line(header + "\n\n".join(clean[: i + 1]), position))
    return lines


def _added(tok: PreTrainedTokenizerBase) -> set[int]:
    return set(tok.get_added_vocab().values())


def _pieces(tok: PreTrainedTokenizerBase, ids: Sequence[int]) -> Iterator[tuple[int, str]]:
    return zip(ids, tok.convert_ids_to_tokens(list(ids)), strict=True)


class _Ids:
    """Stands in for the tokenizer and for what it returns, where the token IDs are given."""

    def __init__(self, ids: Sequence[int]):
        self.ids = ids

    def __call__(self, *args: Any, **kwargs: Any) -> _Ids:
        return self

    def to(self, device: Any) -> dict[str, Any]:
        import torch

        return {"input_ids": torch.tensor([self.ids], device=device)}


def _new_cache() -> Any:
    from transformers import DynamicCache

    class Cache(DynamicCache):
        def crop(self, length: int) -> None:
            """Also takes the length to keep, as the Transformers the reference was written for."""
            drop = length if length < 0 else length - self.get_seq_length()
            if drop < 0:
                super().crop(drop)

    return Cache()


def _fill(model: Any, cache: Any, ids: Sequence[int]) -> None:
    import torch

    new = ids[cache.get_seq_length() :]
    with torch.inference_mode():
        for start in range(0, len(new), 1024):
            part = torch.tensor([new[start : start + 1024]], device=model.device)
            model(part, past_key_values=cache, use_cache=True, logits_to_keep=1)


def _encode(tok: PreTrainedTokenizerBase, text: str) -> list[int]:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return ids if tok.bos_token_id is None else [tok.bos_token_id, *ids]


def _entropy(generation: Any, model: Any, ids: Sequence[int], cache: Any) -> float:
    return float(generation.compute_entropy_ngram(model, _Ids(ids), "", N=1, K=1, kv_cache=cache))


def reference_signal(
    generation: Any, model: Any, tok: PreTrainedTokenizerBase, lines: Sequence[Line]
) -> list[float]:
    """EAT at each line, in bits, as the reference's script computes it."""
    cache, values = _new_cache(), []
    for line in lines:
        # The last token of the prefix is run again, with what the suffix made of it.
        _fill(model, cache, _encode(tok, line.text + "\n\n")[:-1])
        ids = _encode(tok, line.text + REFERENCE_SUFFIX)
        values.append(_entropy(generation, model, ids, cache))
    return values


def reference_entropy(generation: Any, model: Any, ids: Sequence[int]) -> float:
    """The reference's entropy after exactly these tokens, in bits."""
    cache = _new_cache()
    _fill(model, cache, ids[:-1])
    return _entropy(generation, model, ids, cache)


def choose_prefixes(positions: Sequence[int], prompt_tokens: int) -> list[int]:
    """Up to PREFIXES_PER_QUERY checkpoints of a trace, spread over those short enough."""
    fit = [p for p in positions if prompt_tokens + p <= MAX_PREFIX_TOKENS]
    n = min(PREFIXES_PER_QUERY, len(fit))
    return [fit[(2 * i + 1) * len(fit) // (2 * n)] for i in range(n)]


def reference_exits(
    early_stopping: Any, trace: Mapping[str, Any], params: Mapping[str, Any]
) -> int | None:
    """Where the reference's rule exits, in output tokens, or None.

    It reports the checkpoint before the one that met the threshold.
    """
    if not params["from_first"] or params["debias"]:
        raise ValueError("the reference code has only the rule with from_first and without debias")
    if not trace["entropies"]:
        return None
    index = early_stopping.choose_early_stop_point(
        np.array(trace["entropies"]),
        params["alpha"],
        params["delta"],
        min_distance=params["warmup"] - 1,  # It does not count the first checkpoint.
    )
    return None if index == -1 else trace["positions"][index]


def signal_level(prefixes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Our value against the reference on identical token IDs."""
    if len(prefixes) < 30:
        raise ValueError(f"SPEC §8 asks for at least 30 prefixes, and there are {len(prefixes)}")
    gaps = [abs(p["reference_bf16"] - p["reference_fp32"]) for p in prefixes]
    errors = [abs(p["nanoinfer"] - p["reference_fp32"]) for p in prefixes]
    max_tolerance = TOLERANCE_SAFETY * max(gaps)
    mean_tolerance = TOLERANCE_SAFETY * statistics.fmean(gaps)
    return {
        "prefixes": len(prefixes),
        "unit": "bits",
        "max_error": max(errors),
        "max_tolerance": max_tolerance,
        "mean_error": statistics.fmean(errors),
        "mean_tolerance": mean_tolerance,
        "passed": max(errors) <= max_tolerance and statistics.fmean(errors) <= mean_tolerance,
    }


def trace_difference(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Our signal against the reference's on whole traces, where the inserted strings differ.

    It explains the outcome level, and is no part of what must pass.
    """
    pairs = [
        (ours, theirs)
        for t in traces
        for ours, theirs in zip(t["nanoinfer"], t["entropies"], strict=True)
        if ours is not None
    ]
    ours, theirs = np.array(pairs).T
    return {
        "checkpoints": len(pairs),
        "mean_absolute_difference": float(np.abs(ours - theirs).mean()),
        "correlation": float(np.corrcoef(ours, theirs)[0, 1]),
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


def _write_lines(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def _input(manifest: Mapping[str, Any], kind: str) -> Path:
    """The upstream directory of this kind, which must be the one that was pinned."""
    pin = next(i for i in manifest["inputs"] if i["kind"] == kind)
    upstream(pin, kind)
    return Path(pin["path"])


def _driver_version() -> str:
    query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "--id=0"]
    return subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip()


def run_reference(code: Path, signals: Path, queries: int, root: Path, command: str) -> Path:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    generation, _ = load_reference(code)
    manifest = read_manifest(signals, kind="signals", expect=SETUP)
    traces_dir = _input(manifest, "traces")
    spec: RunSpec = read_runspec(_input(manifest, "runspec"))
    prompts = {q["query_id"]: q["prompt_ids"] for q in spec.queries}
    inserted = next(p for p in spec.header["probe_prompts"] if p["name"] == "eat.prefix")["ids"]
    records = read_lines(signals / "signals" / f"{EXTRACTOR}.jsonl")[:queries]
    index = {t["query_id"]: t for t in read_lines(signals / "trace_index.jsonl")}
    outputs = {t["query_id"]: t["output_ids"] for t in read_lines(traces_dir / "traces.jsonl")}

    source = {"revision": manifest["model_revision"]}
    tok = AutoTokenizer.from_pretrained(manifest["model_id"], **source)

    def load(dtype: torch.dtype, device: str) -> Any:
        model = AutoModelForCausalLM.from_pretrained(manifest["model_id"], dtype=dtype, **source)
        return model.to(device).eval()

    commit = repo_commit()
    out = root / f"eat-{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}"
    out.mkdir(parents=True)

    model = load(torch.bfloat16, "cuda")
    prefixes = []
    for r in records[:PREFIX_QUERIES]:
        prompt, output = prompts[r["query_id"]], outputs[r["query_id"]]
        ours = dict(zip(r["positions"], r["values"], strict=True))
        for p in choose_prefixes(r["positions"], len(prompt)):
            ids = [*prompt, *output[:p], *inserted]
            value = reference_entropy(generation, model, ids)
            prefixes.append(
                {"query_id": r["query_id"], "position": p, "ids": ids, "nanoinfer": ours[p]}
                | {"reference_bf16": value}
            )
    with open(out / "reference.jsonl", "w") as f:
        for i, r in enumerate(records):
            last = index[r["query_id"]]["last_exit_pos"]
            ours = dict(zip(r["positions"], r["values"], strict=True))
            lines = reference_lines(tok, prompts[r["query_id"]], outputs[r["query_id"]][:last])
            record = {
                "query_id": r["query_id"],
                "last_exit_pos": last,
                "positions": [line.position for line in lines],
                "entropies": reference_signal(generation, model, tok, lines),
                # Ours at the same places, or null: we have no checkpoint after the last line.
                "nanoinfer": [ours.get(line.position) for line in lines],
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(records)}] query {r['query_id']}: {len(lines)} lines", flush=True)
    del model
    torch.cuda.empty_cache()

    model = load(torch.float32, "cpu")
    for i, prefix in enumerate(prefixes):
        prefix["reference_fp32"] = reference_entropy(generation, model, prefix.pop("ids"))
        print(f"[{i + 1}/{len(prefixes)}] FP32 prefix", flush=True)
    _write_lines(out / "prefixes.jsonl", prefixes)
    results = {
        "run_id": out.name,
        "nanoinfer_commit": commit,
        "command": command,
        "reference_commit": REFERENCE_COMMIT,
        **{f: manifest[f] for f in (*SETUP, "model_revision", "split", "seeds")},
        "traces_manifest_sha256": traces_pin(manifest),
        "device": {
            "name": torch.cuda.get_device_name(0),
            "driver": _driver_version(),
            "cuda": torch.version.cuda,
            "fp32": "cpu",
        },
        "signals": {"path": str(signals), "manifest_sha256": file_sha256(signals / MANIFEST_NAME)},
        "libraries": {"torch": torch.__version__, "transformers": transformers.__version__},
        "files": {n: file_sha256(out / n) for n in ("reference.jsonl", "prefixes.jsonl")},
    }
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return out


class Exits(NamedTuple):
    """The exits of one config on every trace of a reference run: where, or None for none."""

    params: dict[str, Any]
    exit_suffix_id: int
    reference: dict[int, int | None]  # By query_id.
    ours: dict[int, int | None]


def read_exits(early_stopping: Any, run: Path, decisions: Path) -> list[Exits]:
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
        theirs = {q: reference_exits(early_stopping, t, c["params"]) for q, t in traces.items()}
        out.append(Exits(c["params"], c["exit_suffix_id"], theirs, {q: ours[q] for q in traces}))
    return out


def _sweep_params() -> list[dict[str, Any]]:
    (rule,) = json.loads(SWEEP.read_text())["rules"]
    names = ("alpha", "delta", "from_first", "debias", "warmup")
    return [{n: rule[n] for n in names} | {"delta": delta} for delta in rule["delta"]]


def report(run: Path, exits: Sequence[Exits], grades: Path, labels: Path) -> dict[str, Any]:
    """Both levels. Refuses anything less than SPEC §8 asks for, or results of other traces."""
    if [e.params for e in exits] != _sweep_params():
        raise ValueError(f"the decisions are not those of {SWEEP}")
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
    traces = {t["query_id"]: t for t in read_lines(run / "reference.jsonl")}
    length = {q: t["last_exit_pos"] for q, t in traces.items()}

    def outcomes(side: Mapping[int, int | None], suffix: int) -> list[Outcome]:
        return [
            Outcome(length[q], full[q]) if p is None else Outcome(p, graded[q, p, suffix])
            for q, p in side.items()
        ]

    rows = [
        {"params": e.params}
        | outcome_level(
            outcomes(e.reference, e.exit_suffix_id),
            outcomes(e.ours, e.exit_suffix_id),
            [length[q] for q in e.reference],
        )
        for e in exits
    ]
    signal = signal_level(read_lines(run / "prefixes.jsonl"))
    return {
        "signal_level": signal,
        "whole_traces": trace_difference(list(traces.values())),
        "outcome_level": rows,
        "passed": signal["passed"] and all(r["passed"] for r in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m edgeexit.fidelity.eat",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="step", required=True)
    steps = {n: sub.add_parser(n) for n in ("reference", "requests", "report")}
    for p in steps.values():
        p.add_argument("--code", type=Path, required=True, help="checkout of xidulu/EAT")
    steps["reference"].add_argument("--signals", type=Path, required=True)
    steps["reference"].add_argument("--queries", type=int, default=100, help="the first ones")
    steps["reference"].add_argument("--out", type=Path, default=FIDELITY_ROOT)
    for name in ("requests", "report"):
        steps[name].add_argument("--run", type=Path, required=True, help="from `reference`")
        steps[name].add_argument("--decisions", type=Path, required=True)
    steps["requests"].add_argument("--out", type=Path, required=True, help="JSONL file to write")
    steps["report"].add_argument("--grades", type=Path, required=True)
    steps["report"].add_argument("--labels", type=Path, required=True)
    args = parser.parse_args(argv)
    command = "python -m edgeexit.fidelity.eat " + " ".join(argv or sys.argv[1:])

    if args.step == "reference":
        print(run_reference(args.code, args.signals, args.queries, args.out, command))
        return 0
    exits = read_exits(load_reference(args.code)[1], args.run, args.decisions)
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
        _write_lines(args.out, [dict(zip(fields, w, strict=True)) for w in sorted(wanted)])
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
    result |= report(args.run, exits, args.grades, args.labels)
    (args.run / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
