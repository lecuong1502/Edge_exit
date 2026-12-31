"""Compare graded runs with published accuracy (experiments B1-B2, issue #21).

    uv run python -m edgeexit.analysis.accuracy data/grades/RUN [RUN ...] [--out DIR]

Each RUN is a run directory of ``edgeexit.eval``, one per precision of the same model and benchmark.
Reports accuracy with its 95% interval, output and reasoning (CoT) length, overthinking errors, and
the generation speed from the logs of ``edgeexit.analysis.generate``, next to the published numbers
of ``configs/baselines.yaml``. Writes ``results.json`` and ``table.md`` into a new run directory
under ``data/accuracy/``.

Offline only: this module never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edgeexit.analysis.generate import log_path, throughput
from edgeexit.manifest import file_sha256, repo_commit
from edgeexit.paths import CONFIG_DIR, DATA_DIR
from edgeexit.runspec.config import load_model, load_yaml, model_names

BASELINES = CONFIG_DIR / "baselines.yaml"
ACCURACY_ROOT = DATA_DIR / "accuracy"
Z95 = 1.959964
SAME_FIELDS = ("model_id", "model_revision", "benchmark", "split", "sampling", "runspec")


def wilson(correct: float, total: int) -> tuple[float, float]:
    """95% Wilson score interval of a proportion."""
    p, z2 = correct / total, Z95**2
    center = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = Z95 * math.sqrt(p * (1 - p) / total + z2 / (4 * total**2)) / (1 + z2 / total)
    return center - half, center + half


def read_run(directory: Path, kind: str = "grades") -> dict[str, Any]:
    """The results and records of one grading run (``grades``, or ``labels`` of exit answers).

    Refuses records that do not match the results.
    """
    results = json.loads((directory / "results.json").read_text())
    path = directory / f"{kind}.jsonl"
    if file_sha256(path) != results[f"{kind}_sha256"]:
        raise ValueError(f"{path} is not the file its results.json describes")
    with open(path, encoding="utf-8") as f:
        results[kind] = [json.loads(line) for line in f]
    return results


def summarize_run(run: Mapping[str, Any]) -> dict[str, Any]:
    grades, summary = run["grades"], run["summary"]
    accuracy, queries = summary["pass_at_1"], summary["queries"]
    # Over queries: the seeds of one query are not independent, so they do not narrow it.
    low, high = wilson(accuracy * queries, queries)
    lengths = [g["output_tokens"] for g in grades]
    # Up to </think>, or everything if the token limit came first.
    reasoning = [
        g["output_tokens"] if g["think_end_pos"] is None else g["think_end_pos"] for g in grades
    ]
    logs = [log_path(Path(t["path"])) for t in run["traces"]]
    # A speed needs every seed's log: a missing one would understate the time.
    speeds = [throughput(log) for log in logs] if all(log.exists() for log in logs) else []
    return {
        "grade_run": run["run_id"],
        "precision": run["precision"],
        "seeds": len(run["traces"]),
        "queries": queries,
        "traces": len(grades),
        "inputs": run["traces"],
        "accuracy": 100 * accuracy,
        "accuracy_ci95": [100 * low, 100 * high],
        "tokens_mean": statistics.fmean(lengths),
        "tokens_median": statistics.median(lengths),
        "reasoning_tokens_mean": statistics.fmean(reasoning),
        "max_tokens": summary["max_tokens"],
        "errors": summary["errors"],
        "overthinking_stated": summary["overthinking_stated"],
        "overthinking_mentioned": summary["overthinking_mentioned"],
        "speed": {
            "tokens_per_second": sum(s.tokens for s in speeds) / sum(s.seconds for s in speeds),
            "gpu_hours": sum(s.slot_seconds for s in speeds) / 3600,
            "settings": sorted({x for s in speeds for x in s.settings}),
            "log_sha256": [file_sha256(log) for log in logs],
        }
        if speeds
        else None,
    }


def compare(runs: Sequence[Mapping[str, Any]], baselines: Sequence[Mapping[str, Any]]) -> list:
    """One row per run, with each published result and our difference from it."""
    for field in SAME_FIELDS:
        if any(r[field] != runs[0][field] for r in runs):
            raise ValueError(f"the runs differ in {field}")
    precisions = [r["precision"] for r in runs]
    if len(set(precisions)) != len(precisions):
        raise ValueError("two runs have the same precision; grade its seeds together instead")
    if len({frozenset((g["query_id"], g["seed"]) for g in r["grades"]) for r in runs}) != 1:
        raise ValueError("the runs must cover the same queries and seeds")
    rows = []
    for run in runs:
        row = summarize_run(run)
        row["published"] = [
            {
                "ref": b["ref"],
                **b[row["precision"]],
                "difference": row["accuracy"] - b[row["precision"]]["accuracy"],
            }
            for b in baselines
            if row["precision"] in b
        ]
        rows.append(row)
    return rows


def markdown_table(rows: Sequence[Mapping[str, Any]], run_id: str) -> str:
    refs = list(dict.fromkeys(p["ref"] for r in rows for p in r["published"]))
    counted = [
        ref
        for ref in refs
        if any("tokens" in p for r in rows for p in r["published"] if p["ref"] == ref)
    ]
    head = ["Precision", "Accuracy % (95% CI)", *(f"{ref} acc. (ours − theirs)" for ref in refs)]
    head += ["Mean CoT tokens", "Mean output tokens", *(f"{ref} tokens" for ref in counted)]
    head += ["Median tokens", "Cut off", "Overthinking stated / mentioned / errors"]
    head += ["tok/s (rough)", "GPU hours"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for r in rows:
        published = {p["ref"]: p for p in r["published"]}
        accuracy = []
        for ref in refs:
            p = published.get(ref)
            std = f" ± {p['std']}" if p and "std" in p else ""
            accuracy.append(f"{p['accuracy']}{std} ({p['difference']:+.1f})" if p else "—")
        tokens = [str(published.get(ref, {}).get("tokens", "—")) for ref in counted]
        low, high = r["accuracy_ci95"]
        speed = r["speed"]
        cells = [r["precision"], f"{r['accuracy']:.1f} ({low:.1f}–{high:.1f})", *accuracy]
        cells += [
            f"{r['reasoning_tokens_mean']:.0f}",
            f"{r['tokens_mean']:.0f}",
            *tokens,
            f"{r['tokens_median']:.0f}",
        ]
        cells += [f"{r['max_tokens']}/{r['traces']}"]
        cells += [
            f"{r['overthinking_stated']} / {r['overthinking_mentioned']} / {r['errors']}",
            f"{speed['tokens_per_second']:.0f} ({'; '.join(speed['settings'])})" if speed else "—",
            f"{speed['gpu_hours']:.1f}" if speed else "—",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    first = rows[0]
    lines.append(
        f"\nRun `{run_id}`: {first['queries']} queries, {first['seeds']} seed(s). Speed is "
        "wall-clock time from the logs, for planning; it is not a measurement."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m edgeexit.analysis.accuracy",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("runs", type=Path, nargs="+", help="grading run directories")
    parser.add_argument("--out", type=Path, default=ACCURACY_ROOT, help="run directory parent")
    args = parser.parse_args(argv)

    runs = [read_run(d) for d in args.runs]
    names = {load_model(n).model_id: n for n in model_names()}
    baselines = (
        load_yaml(BASELINES).get(names.get(runs[0]["model_id"]), {}).get(runs[0]["benchmark"], [])
    )
    rows = compare(runs, baselines)
    commit = repo_commit()
    run_id = f"acc-{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}"
    out = args.out / run_id
    out.mkdir(parents=True)
    table = markdown_table(rows, run_id)
    results = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nanoinfer_commit": commit,
        "command": "python -m edgeexit.analysis.accuracy " + " ".join(argv or sys.argv[1:]),
        **{field: runs[0][field] for field in SAME_FIELDS},
        "baselines_sha256": file_sha256(BASELINES),
        "baselines": [{"ref": b["ref"], "source": b["source"]} for b in baselines],
        "inputs": [
            {"path": str(d), "results_sha256": file_sha256(d / "results.json")} for d in args.runs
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
