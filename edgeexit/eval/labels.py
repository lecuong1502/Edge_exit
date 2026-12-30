"""Correctness labels: grade the exit answers of one ``nanoinfer answers`` directory (issue #24).

    uv run --group ml python -m edgeexit.eval.labels \\
        --spec data/runspecs/r1-distill-qwen-1.5b/math500 --answers DIR [--out DIR]

Writes ``labels.jsonl``, one record per exit answer, and ``results.json`` into a new run directory
under ``data/labels/`` (docs/SPEC.md §6.6), and prints the summary. An exit answer is graded as a
trace's final text is (§6.10), with the exit suffix in front, since a suffix may open the box.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from edgeexit.eval.grade import detokenize, grade_text, split_text
from edgeexit.eval.runs import input_record, load_tokenizer, write_run
from edgeexit.manifest import MANIFEST_NAME, ManifestError, file_sha256, read_manifest
from edgeexit.paths import DATA_DIR
from edgeexit.runspec.build import read_runspec

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

LABELS_ROOT = DATA_DIR / "labels"
KEY = ("query_id", "seed", "position", "exit_suffix_id")
GRADED = ("answer", "answer_method", "correct", "grading_error")


def grade_answers(
    spec_dir: str | Path, answers_dir: str | Path, tok: PreTrainedTokenizerBase
) -> list[dict[str, Any]]:
    """One record per exit answer, in the order of ``answers.jsonl``."""
    spec_dir, answers_dir = Path(spec_dir), Path(answers_dir)
    spec = read_runspec(spec_dir)
    manifest = read_manifest(answers_dir, kind="answers")
    spec_sha = file_sha256(spec_dir / MANIFEST_NAME)
    if spec_sha not in [i["manifest_sha256"] for i in manifest["inputs"]]:
        raise ManifestError(f"{answers_dir}: made from another run spec than {spec_dir}")
    queries = {q["query_id"]: q for q in spec.queries}
    suffixes = [s["ids"] for s in spec.header["exit_suffixes"]]
    labels = []
    with open(answers_dir / "answers.jsonl", encoding="utf-8") as f:
        for answer in map(json.loads, f):
            # Decoded together, so that a character split between the two is read whole.
            ids = suffixes[answer["exit_suffix_id"]] + answer["output_ids"]
            text = detokenize(tok, ids, eos_ids=spec.header["eos_ids"])
            finished = answer["finish_reason"] == "eos"
            _, final = split_text(text, finished=finished)
            graded = grade_text(queries[answer["query_id"]], "", final, finished=finished)
            labels.append(
                {
                    **{field: answer[field] for field in KEY},
                    **{field: graded[field] for field in GRADED},
                    "answer_tokens": len(answer["output_ids"]),
                    "finish_reason": answer["finish_reason"],
                }
            )
    return labels


def summarize(labels: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not labels:
        raise ValueError("no exit answers to summarize")
    return {
        "queries": len({x["query_id"] for x in labels}),
        "labels": len(labels),
        "exit_suffix_ids": sorted({x["exit_suffix_id"] for x in labels}),
        "correct": sum(x["correct"] for x in labels),
        "no_answer": sum(x["answer"] is None for x in labels),
        "grading_errors": sum(x["grading_error"] is not None for x in labels),
        "max_tokens": sum(x["finish_reason"] == "max_tokens" for x in labels),
        "answer_tokens": sum(x["answer_tokens"] for x in labels),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m edgeexit.eval.labels",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--spec", type=Path, required=True, help="run spec directory")
    parser.add_argument("--answers", type=Path, required=True, help="from `nanoinfer answers`")
    parser.add_argument("--out", type=Path, default=LABELS_ROOT, help="run directory parent")
    args = parser.parse_args(argv)

    spec = read_manifest(args.spec, kind="runspec")
    tok = load_tokenizer(spec["model_id"], spec["model_revision"])
    labels = grade_answers(args.spec, args.answers, tok)
    write_run(
        args.out,
        "labels",
        "labels",
        labels,
        command="python -m edgeexit.eval.labels " + " ".join(argv or sys.argv[1:]),
        made_from=read_manifest(args.answers, kind="answers", verify_files=False),
        inputs={"runspec": input_record(args.spec), "answers": input_record(args.answers)},
        summary=summarize(labels),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
