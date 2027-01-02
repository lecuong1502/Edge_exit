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

import importlib
import json
import sys
import types
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from edgeexit.analysis.curves import read_lines
from edgeexit.fidelity import common
from edgeexit.fidelity.common import (
    PREFIX_QUERIES,
    SETUP,
    Exits,
    byte_ends,
    check_checkout,
    choose_prefixes,
    input_dir,
    new_cache,
    signal_level,
    write_lines,
)
from edgeexit.manifest import read_manifest, repo_commit
from edgeexit.paths import CONFIG_DIR, DATA_DIR
from edgeexit.runspec.build import RunSpec, read_runspec

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

REPO = "xidulu/EAT"
REFERENCE_COMMIT = "93a46f7a8b3d401511389e8a10dc117aa7f9c287"
FIDELITY_ROOT = DATA_DIR / "fidelity" / "eat"
EXTRACTOR = "eat@1"
SWEEP = CONFIG_DIR / "sweeps" / "eat_fidelity.json"
# What the script appends to a prefix (--include_final_answer_str).
REFERENCE_SUFFIX = "\n</think>\nFinal answer: "


class Line(NamedTuple):
    """One line of reasoning at which the reference computes EAT."""

    text: str  # The reasoning up to its end, without the blank line that ends it.
    position: int  # The output tokens up to and with that blank line.


def load_reference(code: Path) -> tuple[Any, Any]:
    """The reference's ``generation_utils`` and ``early_stopping_utils``, at the pinned commit."""
    check_checkout(code, REPO, REFERENCE_COMMIT)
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
    ends = byte_ends(tok, output_ids)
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


class _Ids:
    """Stands in for the tokenizer and for what it returns, where the token IDs are given."""

    def __init__(self, ids: Sequence[int]):
        self.ids = ids

    def __call__(self, *args: Any, **kwargs: Any) -> _Ids:
        return self

    def to(self, device: Any) -> dict[str, Any]:
        import torch

        return {"input_ids": torch.tensor([self.ids], device=device)}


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
    cache, values = new_cache(), []
    for line in lines:
        # The last token of the prefix is run again, with what the suffix made of it.
        _fill(model, cache, _encode(tok, line.text + "\n\n")[:-1])
        ids = _encode(tok, line.text + REFERENCE_SUFFIX)
        values.append(_entropy(generation, model, ids, cache))
    return values


def reference_entropy(generation: Any, model: Any, ids: Sequence[int]) -> float:
    """The reference's entropy after exactly these tokens, in bits."""
    cache = new_cache()
    _fill(model, cache, ids[:-1])
    return _entropy(generation, model, ids, cache)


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


def run_reference(code: Path, signals: Path, queries: int, root: Path, command: str) -> Path:
    import torch
    from transformers import AutoTokenizer

    generation, _ = load_reference(code)
    manifest = read_manifest(signals, kind="signals", expect=SETUP)
    traces_dir = input_dir(manifest, "traces")
    spec: RunSpec = read_runspec(input_dir(manifest, "runspec"))
    prompts = {q["query_id"]: q["prompt_ids"] for q in spec.queries}
    inserted = next(p for p in spec.header["probe_prompts"] if p["name"] == "eat.prefix")["ids"]
    records = read_lines(signals / "signals" / f"{EXTRACTOR}.jsonl")[:queries]
    index = {t["query_id"]: t for t in read_lines(signals / "trace_index.jsonl")}
    outputs = {t["query_id"]: t["output_ids"] for t in read_lines(traces_dir / "traces.jsonl")}

    tok = AutoTokenizer.from_pretrained(manifest["model_id"], revision=manifest["model_revision"])
    commit = repo_commit()
    out = root / f"eat-{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}"
    out.mkdir(parents=True)

    model = common.load_model(manifest, torch.bfloat16, "cuda")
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

    model = common.load_model(manifest, torch.float32, "cpu")
    for i, prefix in enumerate(prefixes):
        prefix["reference_fp32"] = reference_entropy(generation, model, prefix.pop("ids"))
        print(f"[{i + 1}/{len(prefixes)}] FP32 prefix", flush=True)
    write_lines(out / "prefixes.jsonl", prefixes)
    results = common.results(out, command, commit, REFERENCE_COMMIT, signals, manifest)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return out


def read_exits(code: Path, run: Path, decisions: Path) -> list[Exits]:
    _, early_stopping = load_reference(code)
    return common.read_exits(
        lambda trace, config: reference_exits(early_stopping, trace, config["params"]),
        run,
        decisions,
    )


def _sweep_params() -> list[dict[str, Any]]:
    (rule,) = json.loads(SWEEP.read_text())["rules"]
    names = ("alpha", "delta", "from_first", "debias", "warmup")
    return [{n: rule[n] for n in names} | {"delta": delta} for delta in rule["delta"]]


def report(run: Path, exits: Sequence[Exits], grades: Path, labels: Path) -> dict[str, Any]:
    """Both levels. Refuses anything less than SPEC §8 asks for, or results of other traces."""
    if [e.params for e in exits] != _sweep_params():
        raise ValueError(f"the decisions are not those of {SWEEP}")
    rows = common.outcomes(run, exits, grades, labels)
    signal = signal_level(read_lines(run / "prefixes.jsonl"), "bits")
    return {
        "signal_level": signal,
        "whole_traces": trace_difference(read_lines(run / "reference.jsonl")),
        "outcome_level": rows,
        "passed": signal["passed"] and all(r["passed"] for r in rows),
    }


CHECK = common.Check(
    "edgeexit.fidelity.eat", __doc__, REPO, run_reference, FIDELITY_ROOT, read_exits, report
)

if __name__ == "__main__":
    raise SystemExit(common.main(CHECK))
