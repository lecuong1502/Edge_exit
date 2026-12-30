"""Grade the traces of one run spec (issue #20).

    uv run --group ml python -m edgeexit.eval --spec data/runspecs/r1-distill-qwen-1.5b/math500 \\
        --traces DIR [DIR ...] [--out DIR]

Give one trace directory per seed; they must agree on everything else, precision included. Writes
``grades.jsonl``, one record per (query_id, seed), and ``results.json`` into a new run directory
under ``data/grades/``, named by its run ID, and prints the summary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from edgeexit.eval.grade import grade_traces, summarize
from edgeexit.eval.runs import input_record, load_tokenizer, write_run
from edgeexit.manifest import read_manifest
from edgeexit.paths import DATA_DIR

GRADES_ROOT = DATA_DIR / "grades"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m edgeexit.eval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--spec", type=Path, required=True, help="run spec directory")
    parser.add_argument("--traces", type=Path, nargs="+", required=True, help="one per seed")
    parser.add_argument("--out", type=Path, default=GRADES_ROOT, help="run directory parent")
    args = parser.parse_args(argv)

    spec = read_manifest(args.spec, kind="runspec")
    tok = load_tokenizer(spec["model_id"], spec["model_revision"])
    grades = grade_traces(args.spec, args.traces, tok)
    write_run(
        args.out,
        "grade",
        "grades",
        grades,
        command="python -m edgeexit.eval " + " ".join(argv or sys.argv[1:]),
        made_from=read_manifest(args.traces[0], kind="traces", verify_files=False),
        inputs={
            "runspec": input_record(args.spec),
            "traces": [input_record(d) for d in args.traces],
        },
        summary=summarize(grades),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
