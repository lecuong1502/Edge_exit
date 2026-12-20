"""T9: run-to-run variation of energy measurement on a fixed workload (docs/SPEC.md §9).

    uv run python -m edgeexit.analysis.t9 RUN_DIR RUN_DIR RUN_DIR [...] [--out FILE]

Each RUN_DIR holds the ``measurements.jsonl`` of one ``nanoinfer generate --measure`` run of the
same workload: the same run spec, queries, seed, and token limit. The runs must have measured the
same queries with the same token counts, or the workload was not fixed and the check refuses.

For each total over the queries of a run (energy, energy above the idle baseline, GPU time,
wall-clock time), the variation is the spread of the run totals relative to their median:

    spread = (max - min) / median

T9 passes if the spread of the total energy is below the target (5% by default). The report,
JSON on stdout and in ``--out``, also gives the per-query spreads of energy.

Offline only: this reads files that NanoInfer wrote; it never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from edgeexit.analysis.measurements import Measurement, read_measurements

DEFAULT_TARGET = 0.05
MIN_RUNS = 3  # Protocol: at least 3 repetitions per configuration (RESEARCH_PLAN.md §6.5).

METRICS: dict[str, Callable[[Measurement], float]] = {
    "energy_mj": lambda m: float(m.energy_mj),
    "incremental_energy_mj": lambda m: m.incremental_energy_mj,
    "gpu_time_ms": lambda m: m.gpu_time_ms,
    "wall_ms": lambda m: m.wall_ms,
}


def spread(values: Sequence[float]) -> float:
    """(max - min) / median; 0 when all are equal, including all zero."""
    if max(values) == min(values):
        return 0.0
    median = statistics.median(values)
    if median <= 0:
        raise ValueError(f"cannot take a relative spread of {list(values)}: the median is {median}")
    return (max(values) - min(values)) / median


def check_same_workload(runs: Sequence[Sequence[Measurement]], names: Sequence[str]) -> None:
    """Refuse runs that did not measure the same queries with the same token counts."""
    if len(runs) < MIN_RUNS:
        raise ValueError(f"T9 needs at least {MIN_RUNS} runs, not {len(runs)}")

    def workload(run: Sequence[Measurement]) -> list[tuple[int, int, int]]:
        return [(m.query_id, m.prompt_tokens, m.output_tokens) for m in run]

    first = workload(runs[0])
    for run, name in zip(runs[1:], names[1:], strict=True):
        if workload(run) != first:
            raise ValueError(
                f"{name} did not run the workload of {names[0]}: the queries or their token "
                "counts differ"
            )


def t9_report(
    runs: Sequence[Sequence[Measurement]], names: Sequence[str], target: float = DEFAULT_TARGET
) -> dict[str, Any]:
    check_same_workload(runs, names)
    metrics = {}
    for metric, value in METRICS.items():
        totals = [sum(value(m) for m in run) for run in runs]
        metrics[metric] = {
            "per_run": totals,
            "median": statistics.median(totals),
            "spread": spread(totals),
        }
    per_query = [spread([float(run[q].energy_mj) for run in runs]) for q in range(len(runs[0]))]
    energy_spread = metrics["energy_mj"]["spread"]
    return {
        "runs": list(names),
        "queries": len(runs[0]),
        "output_tokens": sum(m.output_tokens for m in runs[0]),
        "idle_power_mw": [run[0].idle_power_mw for run in runs],
        "metrics": metrics,
        "per_query_energy_spread": {
            "median": statistics.median(per_query),
            "max": max(per_query),
        },
        "target": target,
        "within_target": energy_spread < target,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m edgeexit.analysis.t9",
        description="T9: run-to-run variation of energy on a fixed workload.",
    )
    parser.add_argument(
        "runs", type=Path, nargs="+", help="run directories, each with measurements.jsonl"
    )
    parser.add_argument("--target", type=float, default=DEFAULT_TARGET, help="largest spread")
    parser.add_argument("--out", type=Path, help="also write the JSON report here")
    args = parser.parse_args(argv)
    try:
        runs = [read_measurements(d / "measurements.jsonl") for d in args.runs]
        report = t9_report(runs, [str(d) for d in args.runs], args.target)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    spread_pct = 100 * report["metrics"]["energy_mj"]["spread"]
    verdict = "PASS" if report["within_target"] else "FAIL"
    print(
        f"T9: {verdict}: total energy varies by {spread_pct:.2f}% across {len(runs)} runs "
        f"(target < {100 * args.target:g}%)",
        file=sys.stderr,
    )
    return 0 if report["within_target"] else 1


if __name__ == "__main__":
    sys.exit(main())
