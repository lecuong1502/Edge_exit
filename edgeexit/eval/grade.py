"""Detokenize traces, grade their answers, and aggregate over seeds (docs/SPEC.md §6.10).

The overthinking error follows S. Lotfi, P. Kirichenko, S. Li, Z. Liu, "Quantized Reasoning Models
Think They Need to Think Longer, but They Do Not" (arXiv:2606.00206), §4.2: a wrong answer from a
trace whose reasoning reached the correct solution "at some point" without committing to it.
Reimplemented from the paper. Deviation: the paper asks GPT-5 to judge each wrong trace, and we use
two string tests, which need no model and are reproducible:

- ``overthinking_stated``: the reasoning states the gold answer as an answer, in ``\\boxed{}`` or
  "the answer is X". Strict: it misses a solution that is reached but not announced this way.
- ``overthinking_mentioned``: the gold answer occurs anywhere in the reasoning. Loose: a short
  answer can occur by chance. Null for multiple choice, where every letter is in the question.

Offline only: this module never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from edgeexit.eval.answers import (
    GradingError,
    extract_answer,
    given_answers,
    is_correct,
    mentions,
)
from edgeexit.manifest import MANIFEST_NAME, ManifestError, file_sha256, read_manifest
from edgeexit.runspec.build import read_runspec

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

THINK_END = "</think>"
# Manifest fields that every trace set graded together must share: seeds are the only difference.
SAME_FIELDS = ("precision", "lm_head_dtype", "checkpoint_sha256", "split", "sampling")


def split_text(text: str, *, finished: bool) -> tuple[str, str]:
    """The reasoning, and the final text, in which the answer is looked for.

    The final text is what follows the first ``</think>``. A text that ends by itself
    (``finished``) without one is all final text, and its reasoning is the same text. A text cut
    off by the token limit before ``</think>`` has no final text: whatever it boxed on the way, it
    was still reasoning.
    """
    reasoning, think_end, final = text.partition(THINK_END)
    if not think_end and finished:
        final = text
    return reasoning, final


def detokenize(
    tok: PreTrainedTokenizerBase, output_ids: Sequence[int], *, eos_ids: Sequence[int]
) -> str:
    """The output's text, without a closing EOS token; other special tokens stay visible."""
    ids = list(output_ids)
    if ids and ids[-1] in eos_ids:
        ids.pop()
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def grade_text(
    query: Mapping[str, Any], reasoning: str, final: str, *, finished: bool
) -> dict[str, Any]:
    """Grade one answer to ``query``, a run spec record; ``finished``: it ended with EOS."""
    gold, choices = query["gold_answer"], query["meta"].get("choices")
    answer = extract_answer(final, conclusion=finished and not choices)
    error = None
    correct = False
    if answer.text is not None:
        try:
            correct = is_correct(gold, answer.text, choices=choices)
        except GradingError as e:
            error = str(e)

    def states_gold() -> bool:
        for candidate in dict.fromkeys(given_answers(reasoning)):
            try:
                if is_correct(gold, candidate, choices=choices):
                    return True
            except GradingError:
                continue  # an intermediate expression math-verify cannot read
        return False

    stated = not correct and states_gold()
    mentioned = None if choices else not correct and (stated or mentions(gold, reasoning))
    return {
        "answer": answer.text,
        "answer_method": answer.method,
        "correct": correct,
        "grading_error": error,
        "overthinking_stated": stated,
        "overthinking_mentioned": mentioned,
    }


def grade_traces(
    spec_dir: str | Path, trace_dirs: Sequence[str | Path], tok: PreTrainedTokenizerBase
) -> list[dict[str, Any]]:
    """One record per trace, keyed by (query_id, seed); the trace sets differ only in seed."""
    spec_dir = Path(spec_dir)
    spec = read_runspec(spec_dir)
    spec_sha = file_sha256(spec_dir / MANIFEST_NAME)
    queries = {q["query_id"]: q for q in spec.queries}
    # The prompt has closed the think block, so the output is an answer from its first token.
    answers_at_once = "prompt_variant" in spec.header
    expect = {
        "model_id": spec.model["model_id"],
        "model_revision": spec.model["revision"],
        "benchmark": spec.benchmark["name"],
    }
    grades: dict[tuple[int, int | None], dict[str, Any]] = {}
    covered: set[int] | None = None
    for directory in map(Path, trace_dirs):
        manifest = read_manifest(directory, kind="traces", expect=expect)
        expect |= {f: manifest[f] for f in SAME_FIELDS}
        if spec_sha not in [i["manifest_sha256"] for i in manifest["inputs"]]:
            raise ManifestError(f"{directory}: made from another run spec than {spec_dir}")
        seen = set()
        with open(directory / "traces.jsonl", encoding="utf-8") as f:
            for trace in map(json.loads, f):
                key = trace["query_id"], trace["seed"]
                if key in grades:
                    raise ValueError(f"{directory}: query {key[0]} seed {key[1]} occurs twice")
                text = detokenize(tok, trace["output_ids"], eos_ids=spec.header["eos_ids"])
                query = queries[trace["query_id"]]
                finished = trace["finish_reason"] == "eos"
                reasoning, final = split_text(text, finished=finished)
                if answers_at_once and THINK_END not in text:
                    reasoning, final = "", text
                grades[key] = {
                    "query_id": trace["query_id"],
                    "seed": trace["seed"],
                    "source_id": query["source_id"],
                    "gold_answer": query["gold_answer"],
                    **grade_text(query, reasoning, final, finished=finished),
                    "output_tokens": len(trace["output_ids"]),
                    "think_end_pos": trace["think_end_pos"],
                    "finish_reason": trace["finish_reason"],
                }
                seen.add(trace["query_id"])
        if covered is not None and seen != covered:
            raise ValueError(f"{directory}: every seed must cover the same queries")
        covered = seen
    return list(grades.values())


def summarize(grades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """pass@1 averaged over seeds, and overthinking errors as a share of all traces."""
    if not grades:
        raise ValueError("no traces to summarize")
    by_seed: dict[str, list[bool]] = {}
    for g in grades:
        by_seed.setdefault(str(g["seed"]), []).append(g["correct"])
    per_seed = {seed: sum(c) / len(c) for seed, c in by_seed.items()}
    summary = {
        "queries": len({g["query_id"] for g in grades}),
        "traces": len(grades),
        "pass_at_1": sum(per_seed.values()) / len(per_seed),
        "pass_at_1_by_seed": per_seed,
        "errors": sum(not g["correct"] for g in grades),
        "no_answer": sum(g["answer"] is None for g in grades),
        "grading_errors": sum(g["grading_error"] is not None for g in grades),
        "max_tokens": sum(g["finish_reason"] == "max_tokens" for g in grades),
    }
    for field in ("overthinking_stated", "overthinking_mentioned"):
        known = None not in [g[field] for g in grades]
        count = sum(g[field] for g in grades) if known else None
        summary[field] = count
        summary[f"{field}_rate"] = count / len(grades) if known else None
    return summary
