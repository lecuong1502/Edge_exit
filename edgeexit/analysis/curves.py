"""Accuracy-vs-token curves of stopping rules, from replayed exit decisions (issue #25).

    uv run python -m edgeexit.analysis.curves requests data/decisions/... --out requests.jsonl
    uv run python -m edgeexit.analysis.curves build --grades data/grades/RUN \\
        --decisions data/decisions/... --labels data/labels/RUN [--point nothinking=data/grades/RUN]

``requests`` lists the exits of ``edgeexit-replay`` for ``nanoinfer answers --requests``. Once those
exit answers are graded (``edgeexit.eval.labels``), ``build`` gives every config its accuracy and
its mean output tokens (docs/SPEC.md §6.12). A trace that a config does not stop counts as it was
graded in full. ``--point`` adds a run of other prompts, such as NoThinking, as a row of its own.
Writes ``results.json`` and ``table.md`` into a new run directory under ``data/curves/``.

Offline only: this module never runs on a measured path (ADR-0002), and applies no stopping rule
(ADR-0004).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from edgeexit.analysis.accuracy import read_run, wilson
from edgeexit.manifest import MANIFEST_NAME, ManifestError, file_sha256, read_manifest, repo_commit
from edgeexit.paths import DATA_DIR

CURVES_ROOT = DATA_DIR / "curves"
SAME_FIELDS = ("model_id", "model_revision", "benchmark", "split", "precision")
Trace = tuple[int, int | None]  # query_id, seed
Exit = tuple[Trace, int, int]  # trace, exit position, exit suffix


class Outcome(NamedTuple):
    """How one trace ends, stopped or not."""

    correct: bool
    tokens: int  # Output tokens: up to the exit, and the exit answer.


def _read_lines(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def requests(decisions: Sequence[Path]) -> list[dict[str, int]]:
    """The distinct exits of these decisions, as ``nanoinfer answers --requests`` reads them."""
    exits, traces = set(), set()
    for directory in decisions:
        manifest = read_manifest(directory, kind="decisions")
        traces.add(_traces_pin(_upstream(manifest["inputs"][0], "signals")))
        if len(traces) > 1:
            raise ValueError("the decisions are on several sets of traces; ask for each on its own")
        for d in _read_lines(directory / "decisions.jsonl"):
            if d["exit_pos"] is not None:
                exits.add((d["query_id"], d["exit_pos"], d["exit_suffix_id"]))
    fields = ("query_id", "position", "exit_suffix_id")
    return [dict(zip(fields, e, strict=True)) for e in sorted(exits)]


def _upstream(pin: Mapping[str, str], kind: str) -> dict[str, Any]:
    """The manifest of an upstream directory, which must be the one that was pinned."""
    path = Path(pin["path"]) / MANIFEST_NAME
    if not path.exists() or file_sha256(path) != pin["manifest_sha256"]:
        raise ManifestError(f"{path} changed since its results were made; make them again")
    return read_manifest(path.parent, kind=kind, verify_files=False)


def _traces_pin(manifest: Mapping[str, Any]) -> str:
    return next(i["manifest_sha256"] for i in manifest["inputs"] if i["kind"] == "traces")


def _full_outcomes(run: Mapping[str, Any]) -> dict[Trace, Outcome]:
    return {
        (g["query_id"], g["seed"]): Outcome(g["correct"], g["output_tokens"]) for g in run["grades"]
    }


def _exit_outcomes(labels: Sequence[Path], traces: set[str]) -> dict[Exit, Outcome]:
    out = {}
    for directory in labels:
        run = read_run(directory, "labels")
        if _traces_pin(_upstream(run["answers"], "answers")) not in traces:
            raise ManifestError(f"{directory} grades exit answers of other traces")
        for x in run["labels"]:
            key = ((x["query_id"], x["seed"]), x["position"], x["exit_suffix_id"])
            out[key] = Outcome(x["correct"], x["position"] + x["answer_tokens"])
    return out


def _probe_costs(signals: Path, extractors: Sequence[str]) -> dict[str, dict[Trace, float]]:
    """The mean probe tokens of a checkpoint, by extractor and trace."""
    out = {}
    for name in extractors:
        records = _read_lines(signals / "signals" / f"{name}.jsonl")
        out[name] = {
            (r["query_id"], r["seed"]): r["probe_tokens"] / max(len(r["positions"]), 1)
            for r in records
        }
    return out


def _decisions(
    directories: Sequence[Path], traces: set[str]
) -> list[tuple[dict[str, Any], dict[Trace, dict[str, Any]]]]:
    """Every config with its decision for each trace, in the order they are given.

    A config may be spread over several directories, one per seed.
    """
    configs: dict[str, dict[Trace, dict[str, Any]]] = {}
    for directory in directories:
        manifest = read_manifest(directory, kind="decisions")
        if _traces_pin(_upstream(manifest["inputs"][0], "signals")) not in traces:
            raise ManifestError(f"{directory} decides on other traces")
        names = {}
        for c in _read_lines(directory / "configs.jsonl"):
            config = {k: c[k] for k in ("rule", "extractor", "exit_suffix_id", "params")}
            names[c["config"]] = json.dumps(config)
        costs = _probe_costs(Path(manifest["inputs"][0]["path"]), manifest["extractors"])
        for d in _read_lines(directory / "decisions.jsonl"):
            by_trace = configs.setdefault(names[d["config"]], {})
            trace = (d["query_id"], d["seed"])
            if trace in by_trace:
                raise ValueError(f"{directory} decides again on a config that another one has")
            extractor = json.loads(names[d["config"]])["extractor"]
            cost = costs[extractor][trace] if extractor else 0.0
            by_trace[trace] = d | {"probe_tokens": cost * d["checkpoints_evaluated"]}
    return [(json.loads(name), by_trace) for name, by_trace in configs.items()]


def _score(outcomes: Mapping[Trace, Outcome], full: Mapping[Trace, Outcome]) -> dict[str, Any]:
    """The point that ``outcomes`` make, and how it differs from full CoT on the same traces."""
    if outcomes.keys() != full.keys():
        raise ValueError("every row must cover the same queries and seeds as the graded traces")
    accuracy = statistics.fmean(o.correct for o in outcomes.values())
    queries = len({query_id for query_id, _ in full})
    # Over queries: the seeds of one query are not independent, so they do not narrow it.
    low, high = wilson(accuracy * queries, queries)
    return {
        "accuracy": 100 * accuracy,
        "accuracy_ci95": [100 * low, 100 * high],
        "tokens_mean": statistics.fmean(o.tokens for o in outcomes.values()),
        "traces": len(full),
        # Right answers of full CoT lost, and wrong ones made right.
        "lost": sum(full[t].correct and not o.correct for t, o in outcomes.items()),
        "gained": sum(o.correct and not full[t].correct for t, o in outcomes.items()),
    }


def curves(
    grades: Path,
    decisions: Sequence[Path],
    labels: Sequence[Path],
    points: Mapping[str, Path] | None = None,
) -> list[dict[str, Any]]:
    """One row per config, in the order of the decisions, then one per point."""
    full_run = read_run(grades)
    traces = {t["manifest_sha256"] for t in full_run["traces"]}
    full = _full_outcomes(full_run)
    answers = _exit_outcomes(labels, traces)

    rows = []
    missing: set[Exit] = set()
    for config, by_trace in _decisions(decisions, traces):
        exits = {
            t: (t, d["exit_pos"], d["exit_suffix_id"])
            for t, d in by_trace.items()
            if d["exit_pos"] is not None
        }
        if absent := set(exits.values()) - answers.keys():
            missing |= absent
            continue
        # A trace without a graded result shows in _score().
        outcomes = {t: answers[exits[t]] if t in exits else full.get(t) for t in by_trace}
        read = statistics.fmean(d["checkpoints_evaluated"] for d in by_trace.values())
        row = {"point": None, **config, "exits": len(exits), "checkpoints_mean": read}
        row["probe_tokens_mean"] = statistics.fmean(d["probe_tokens"] for d in by_trace.values())
        rows.append(row | _score(outcomes, full))
    if missing:
        raise ValueError(
            f"{len(missing)} exits have no graded answer; generate them with "
            "`nanoinfer answers --requests` and grade them with edgeexit.eval.labels"
        )

    for name, directory in (points or {}).items():
        run = read_run(directory)
        if traces & {t["manifest_sha256"] for t in run["traces"]}:
            raise ValueError(f"{directory} grades the traces of {grades}, not a run of its own")
        for field in (*SAME_FIELDS, "sampling"):
            if run[field] != full_run[field]:
                raise ValueError(f"{directory} and {grades} differ in {field}")
        row = {"point": name, "rule": None, "extractor": None, "exit_suffix_id": None}
        row |= {"params": {}, "exits": 0, "checkpoints_mean": 0.0, "probe_tokens_mean": 0.0}
        rows.append(row | _score(_full_outcomes(run), full))
    return rows


def markdown_table(rows: Sequence[Mapping[str, Any]], run_id: str) -> str:
    head = ["Config", "Extractor", "Accuracy % (95% CI)", "Mean output tokens", "Exits"]
    head += ["Lost / gained", "Checkpoints per trace", "Mean probe tokens"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for r in rows:
        params = ", ".join(f"{k}={v}" for k, v in r["params"].items())
        low, high = r["accuracy_ci95"]
        cells = [
            (r["point"] or r["rule"]) + (f" ({params})" if params else ""),
            r["extractor"] or "—",
            f"{r['accuracy']:.1f} ({low:.1f}–{high:.1f})",
            f"{r['tokens_mean']:.0f}",
            f"{r['exits']}/{r['traces']}",
            f"{r['lost']} / {r['gained']}",
            f"{r['checkpoints_mean']:.1f}",
            f"{r['probe_tokens_mean']:.0f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append(
        f"\nRun `{run_id}`. Output tokens are the main sequence up to the exit plus the exit "
        "answer; probe tokens, on side branches, come on top. Lost / gained: "
        "right answers of full CoT that became wrong, and the reverse."
    )
    return "\n".join(lines)


def _point(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not (name and sep and path):
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=GRADING_RUN")
    return name, Path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m edgeexit.analysis.curves",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("requests", help="list the exits that need an answer")
    ask.add_argument("decisions", type=Path, nargs="+", help="from edgeexit-replay")
    ask.add_argument("--out", type=Path, required=True, help="JSONL file to write")
    build = sub.add_parser("build", help="accuracy and tokens of every config")
    build.add_argument("--grades", type=Path, required=True, help="grading run of the traces")
    build.add_argument("--decisions", type=Path, nargs="+", required=True)
    build.add_argument("--labels", type=Path, nargs="+", default=[], help="graded exit answers")
    build.add_argument("--point", type=_point, action="append", default=[], metavar="NAME=RUN")
    build.add_argument("--out", type=Path, default=CURVES_ROOT, help="run directory parent")
    args = parser.parse_args(argv)

    if args.command == "requests":
        records = requests(args.decisions)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r) + "\n" for r in records))
        print(f"{len(records)} exit answers to generate: {args.out}")
        return 0

    points = dict(args.point)
    rows = curves(args.grades, args.decisions, args.labels, points)
    commit = repo_commit()
    run_id = f"curves-{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}"
    out = args.out / run_id
    out.mkdir(parents=True)
    table = markdown_table(rows, run_id)
    graded = json.loads((args.grades / "results.json").read_text())
    runs = [args.grades, *args.labels, *points.values()]
    results = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nanoinfer_commit": commit,
        "command": "python -m edgeexit.analysis.curves " + " ".join(argv or sys.argv[1:]),
        **{field: graded[field] for field in SAME_FIELDS},
        "inputs": [
            *({"path": str(d), "results_sha256": file_sha256(d / "results.json")} for d in runs),
            *(
                {"path": str(d), "manifest_sha256": file_sha256(d / MANIFEST_NAME)}
                for d in args.decisions
            ),
        ],
        "rows": rows,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    (out / "table.md").write_text(table + "\n")
    print(table)
    print(f"results: {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
