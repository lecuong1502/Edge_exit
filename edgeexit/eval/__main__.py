"""Grade the traces of one run spec (issue #20).

    uv run --group ml python -m edgeexit.eval --spec data/runspecs/r1-distill-qwen-1.5b/math500 \\
        --traces DIR [DIR ...] [--out DIR]

Give one trace directory per seed; they must agree on everything else, precision included. Writes
``grades.jsonl``, one record per (query_id, seed), and ``results.json`` into a new run directory
under ``data/grades/``, named by its run ID, and prints the summary.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from edgeexit.eval.grade import grade_traces, summarize
from edgeexit.manifest import MANIFEST_NAME, file_sha256, read_manifest, repo_commit
from edgeexit.paths import DATA_DIR

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

GRADES_ROOT = DATA_DIR / "grades"
LIBRARIES = ("math-verify", "latex2sympy2-extended", "sympy", "transformers", "tokenizers")


def load_tokenizer(model_id: str, revision: str) -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, revision=revision)


def _input(directory: Path) -> dict[str, str]:
    return {"path": str(directory), "manifest_sha256": file_sha256(directory / MANIFEST_NAME)}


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
    traces = read_manifest(args.traces[0], kind="traces", verify_files=False)

    commit = repo_commit()
    run_id = f"grade-{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}"
    out = args.out / run_id
    out.mkdir(parents=True)
    with open(out / "grades.jsonl", "w", encoding="utf-8") as f:
        for g in grades:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    results = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nanoinfer_commit": commit,
        "command": "python -m edgeexit.eval " + " ".join(argv or sys.argv[1:]),
        "model_id": spec["model_id"],
        "model_revision": spec["model_revision"],
        "benchmark": spec["benchmark"],
        "split": spec["split"],
        "precision": traces["precision"],
        "sampling": traces["sampling"],
        "runspec": _input(args.spec),
        "traces": [_input(d) for d in args.traces],
        "grades_sha256": file_sha256(out / "grades.jsonl"),
        "libraries": {lib: importlib.metadata.version(lib) for lib in LIBRARIES},
        "summary": summarize(grades),
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(results["summary"], indent=2))
    print(f"results: {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
