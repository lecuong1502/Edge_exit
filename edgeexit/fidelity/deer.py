"""Fidelity check of DEER against its reference code (docs/SPEC.md §8, issue #27).

DEER: C. Yang, Q. Si et al. Dynamic Early Exit in Reasoning Models. arXiv:2504.15895. Reference
code: iie-ycx/DEER (MIT) at ``REFERENCE_COMMIT``, ``vllm-deer.py``, its script for R1-Distill
models. Give a checkout of your own with ``--code``.

    uv run --group ml python -m edgeexit.fidelity.deer reference --code DIR --signals DIR
    uv run --group ml python -m edgeexit.fidelity.deer requests --code DIR --run RUN \\
        --decisions DIR --out FILE
    uv run --group ml python -m edgeexit.fidelity.deer report --code DIR --run RUN \\
        --decisions DIR --grades data/grades/RUN --labels data/labels/RUN

``reference`` runs the reference signal on the stored traces that the signals were made from, into a
new run directory ``data/fidelity/deer/<run-id>/``. ``requests`` lists the exits of both sides, for
``nanoinfer answers --requests``; the decisions are those of ``edgeexit-replay`` with
``configs/sweeps/deer_fidelity.json``. ``report`` writes both levels of the check to ``report.json``
in the run directory.

The reference's function for the confidence is called as it is. The rest of the script is one
function around a vLLM engine, so ``reference_cues()`` and ``Trials`` do what it does: cut the text
before each "Wait", append the inducer to the text, tokenize all of it again, and decode until a
stop string or 20 tokens. ``deer@1`` is compared with the script's defaults, and ``deer_paper@1``
with ``--policy avg2`` and a ``--max_judge_steps`` no trace reaches. What differs from the script:
- HF Transformers runs the model, in BF16, instead of vLLM;
- the trial answer is greedy, as in the paper and in the repository's other script
  (``vanilla_deer.py``). ``vllm-deer.py`` has its temperature commented out there, so it samples at
  vLLM's default, 1. ``reference`` also runs that, and ``report`` shows its outcomes beside the
  check as ``as_scripted``; they are no part of what must pass;
- a trial answer of one token gives the confidence 0, where the script fails and ends the query with
  an error record;
- no trial where the script has one without a cue: when the output ends before ``</think>``;
- the thinking limit (``--think_ratio``) is off. It is a token budget, a rule of its own;
- the reasoning is a stored trace. The script goes on from "Wait" even where the model wrote a
  longer token, such as "Waiting", and so changes what follows;
- the prompt is the trace's, with the instruction in the user's turn; the script puts it in a system
  message;
- the prompt has one BOS token. The script's text has one already, and vLLM adds another.

Offline only: this module never runs on a measured path (ADR-0002). ``reference_exit()`` repeats the
script's own test and limit, which are inside its main(), to compare with ours; the stopping rule
that the project uses stays in ``exitrules`` (ADR-0004).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
import warnings
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple
from unittest import mock

from edgeexit.analysis.curves import read_lines
from edgeexit.fidelity import common
from edgeexit.fidelity.common import (
    MIN_PREFIXES,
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
from edgeexit.runspec.patterns import encode

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase

REPO = "iie-ycx/DEER"
REFERENCE_COMMIT = "c9dd19fbffa27f841cfe47502d015b63811b4d1b"
FIDELITY_ROOT = DATA_DIR / "fidelity" / "deer"
SWEEP = CONFIG_DIR / "sweeps" / "deer_fidelity.json"

# Constants inside the script's main().
CUE = "Wait"
INDUCER = "\n**Final Answer**\n\\boxed"
STOPS = [" }", "}\n", "}\n\n", "}.", "}.\n", "}\\", "}}", ")}", ")}.", ")}\n"]
TRIAL_TOKENS = 20

# The script's options that each extractor stands for.
POLICY = {"deer@1": "avg1", "deer_paper@1": "avg2"}
MAX_JUDGE_STEPS = {"deer@1": 10, "deer_paper@1": None}

# Signal level: where the two most likely tokens of some step are closer than this in log
# probability, BF16 rounding alone can change the trial answer, and then the confidences are those
# of two answers. Such prefixes are left out, and so are those where the reference's own trial
# answers in BF16 and FP32 differ, since their gap would widen the tolerance for all.
NEAR_TIE = 0.5
PREFIXES_PER_QUERY = 3

# The sampled trial answers of ``as_scripted``.
SAMPLED = {"temperature": 1.0, "seed": 0}


class Cue(NamedTuple):
    """One place where the reference pauses."""

    text: str  # The prompt and the reasoning before the cue.
    position: int  # The output tokens that end before it.


class Trial(NamedTuple):
    ids: list[int]
    logprobs: list[float]
    margin: float  # The smallest gap in log probability between the two most likely tokens.


def load_reference(code: Path) -> Any:
    """The reference's ``vllm-deer.py``, at the pinned commit."""
    check_checkout(code, REPO, REFERENCE_COMMIT)
    return import_reference(code)


def import_reference(code: Path) -> Any:
    # What it imports for its main() only, which we do not run.
    vllm = types.SimpleNamespace(LLM=None, SamplingParams=None)
    outputs = types.SimpleNamespace(CompletionOutput=None)
    stubs = {"vllm": vllm, "vllm.outputs": outputs, "nltk": types.SimpleNamespace(ngrams=None)}
    spec = importlib.util.spec_from_file_location("vllm_deer", code / "vllm-deer.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs), warnings.catch_warnings():
        spec.loader.exec_module(module)
    return module


def reference_cues(
    tok: PreTrainedTokenizerBase,
    prompt_ids: Sequence[int],
    output_ids: Sequence[int],
    last_exit_pos: int,
) -> list[Cue]:
    """Every cue of a trace up to ``last_exit_pos``, as the script finds them in the text."""
    prompt = tok.decode(prompt_ids, skip_special_tokens=False)
    if encode(tok, prompt) != list(prompt_ids):
        raise ValueError("the prompt's text does not give its tokens back")
    # With the token after the last exit, which may be a cue.
    output = list(output_ids[: last_exit_pos + 1])
    text, ends = tok.decode(output, skip_special_tokens=True), byte_ends(tok, output)
    # A character may be cut in half at the end.
    if len(text.encode()) != (ends[-1] if ends else 0) and not text.endswith("\ufffd"):
        raise ValueError("the output's text does not have the length of its tokens")
    cues = []
    at = text.find(CUE)
    while at >= 0:
        start = len(text[:at].encode())
        position = sum(end <= start for end in ends)
        if position <= last_exit_pos:
            cues.append(Cue(prompt + text[:at], position))
        at = text.find(CUE, at + len(CUE))
    return cues


class Trials:
    """Trial answers after growing prefixes of one trace, which share a KV cache."""

    def __init__(self, model: Any, tok: PreTrainedTokenizerBase):
        self.model, self.tok = model, tok
        self.cache, self.held = new_cache(), []  # The tokens in the cache.

    def _run(self, ids: Sequence[int]) -> torch.Tensor:
        """The log probabilities of the token after ``ids``."""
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
        return torch.log_softmax(out.logits[0, -1].float(), dim=-1)

    def decode(self, ids: Sequence[int], generator: torch.Generator | None = None) -> Trial:
        """Greedy, or sampled at temperature 1 with a ``generator``."""

        found: list[int] = []
        logprobs: list[float] = []
        margin = math.inf
        while len(found) < TRIAL_TOKENS:
            p = self._run([*ids, *found])
            first, second = p.topk(2).values.tolist()
            margin = min(margin, first - second)
            drawn = p.argmax() if generator is None else _draw(p, generator)
            found.append(int(drawn))
            logprobs.append(float(p[drawn]))
            text = self.tok.decode(found, skip_special_tokens=True)
            if found[-1] == self.tok.eos_token_id or any(s in text for s in STOPS):
                break
        return Trial(found, logprobs, margin)


def _draw(logprobs: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    import torch

    return torch.multinomial(logprobs.exp(), 1, generator=generator)[0]


def confidence(reference: Any, trial: Trial, policy: str) -> float:
    """The reference's confidence. It gets what vLLM returns: per token, a dict by token ID."""
    if len(trial.ids) < 2:
        return 0.0
    found = [
        {i: types.SimpleNamespace(logprob=p)}
        for i, p in zip(trial.ids, trial.logprobs, strict=True)
    ]
    return float(reference.calculate_average_max_prob_from_logprobs(found, policy))


def confidences(reference: Any, trial: Trial) -> dict[str, float]:
    return {policy: confidence(reference, trial, policy) for policy in ("avg1", "avg2")}


def reference_exit(
    trace: Mapping[str, Any], config: Mapping[str, Any], trials: str = "greedy"
) -> int | None:
    """Where the script exits with the options of the config's extractor."""
    name = config["extractor"]
    values = [c[POLICY[name]] for c in trace[trials]][: MAX_JUDGE_STEPS[name]]
    threshold = config["params"]["threshold"]
    return next(
        (p for p, c in zip(trace["positions"], values, strict=False) if c > threshold), None
    )


def run_reference(code: Path, signals: Path, queries: int, root: Path, command: str) -> Path:
    import torch
    from transformers import AutoTokenizer

    reference = load_reference(code)
    manifest = read_manifest(signals, kind="signals", expect=SETUP)
    traces_dir = input_dir(manifest, "traces")
    spec: RunSpec = read_runspec(input_dir(manifest, "runspec"))
    prompts = {q["query_id"]: q["prompt_ids"] for q in spec.queries}
    inducer = next(p for p in spec.header["probe_prompts"] if p["name"] == "deer.inducer")
    stop = next(x for x in spec.header["stop_strings"] if x["name"] == "deer.trial_answer")
    if inducer["text"] != INDUCER or stop["strings"] != STOPS:
        raise ValueError("the run spec's strings are not those of the script")
    ours = {
        name: {
            r["query_id"]: dict(zip(r["positions"], r["values"], strict=True))
            for r in read_lines(signals / "signals" / f"{name}.jsonl")
        }
        for name in POLICY
    }
    index = read_lines(signals / "trace_index.jsonl")[:queries]
    outputs = {t["query_id"]: t["output_ids"] for t in read_lines(traces_dir / "traces.jsonl")}
    tok = AutoTokenizer.from_pretrained(manifest["model_id"], revision=manifest["model_revision"])
    commit = repo_commit()
    out = root / f"deer-{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}"
    out.mkdir(parents=True)

    model = common.load_model(manifest, torch.bfloat16, "cuda")
    prefixes = []
    for t in index[:PREFIX_QUERIES]:
        q = t["query_id"]
        prompt, trials = prompts[q], Trials(model, tok)
        for p in choose_prefixes(list(ours["deer@1"][q]), len(prompt), PREFIXES_PER_QUERY):
            ids = [*prompt, *outputs[q][:p], *inducer["ids"]]
            trial = trials.decode(ids)
            prefixes.append(
                {
                    "query_id": q,
                    "position": p,
                    "ids": ids,
                    "nanoinfer": {POLICY[name]: ours[name][q][p] for name in POLICY},
                    "reference_bf16": confidences(reference, trial),
                    "trial_bf16": trial.ids,
                }
            )
    del model, trials  # FP32 runs on the CPU, and comes first, since it says if there is a check.
    torch.cuda.empty_cache()

    model = common.load_model(manifest, torch.float32, "cpu")
    for i, prefix in enumerate(prefixes):
        trial = Trials(model, tok).decode(prefix.pop("ids"))
        prefix["reference_fp32"] = confidences(reference, trial)
        prefix |= {"trial_fp32": trial.ids, "margin": trial.margin}
        print(f"[{i + 1}/{len(prefixes)}] FP32 prefix", flush=True)
    write_lines(out / "prefixes.jsonl", prefixes)
    clear_prefixes(prefixes)  # Before the long pass: raises if too few are left.
    del model

    model = common.load_model(manifest, torch.bfloat16, "cuda")
    generator = torch.Generator("cuda").manual_seed(SAMPLED["seed"])
    with open(out / "reference.jsonl", "w") as f:
        for i, t in enumerate(index):
            q, last = t["query_id"], t["last_exit_pos"]
            cues, trials = reference_cues(tok, prompts[q], outputs[q], last), Trials(model, tok)
            greedy, sampled = [], []
            for cue in cues:
                ids = encode(tok, cue.text + INDUCER)
                greedy.append(confidences(reference, trials.decode(ids)))
                sampled.append(confidences(reference, trials.decode(ids, generator)))
            record = {
                "query_id": q,
                "last_exit_pos": last,
                "positions": [c.position for c in cues],
                "greedy": greedy,
                "sampled": sampled,
                # Ours at the same places, or null where we have no checkpoint.
                "nanoinfer": [ours["deer_paper@1"][q].get(c.position) for c in cues],
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(index)}] query {q}: {len(cues)} cues", flush=True)
    results = common.results(out, command, commit, REFERENCE_COMMIT, signals, manifest)
    results |= {"near_tie": NEAR_TIE, "sampled": SAMPLED}
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return out


def _scripted(run: Path, exits: Sequence[Exits]) -> list[Exits]:
    """The same configs with the script's sampled trial answers."""
    traces = read_lines(run / "reference.jsonl")
    return [
        e._replace(
            reference={
                t["query_id"]: reference_exit(
                    t, {"extractor": e.extractor, "params": e.params}, "sampled"
                )
                for t in traces
            },
            gated=False,
        )
        for e in exits
    ]


def read_exits(code: Path, run: Path, decisions: Path) -> list[Exits]:
    """Every config against the greedy reference, then every config against the sampled one."""
    exits = common.read_exits(reference_exit, run, decisions)
    if [(e.extractor, e.params) for e in exits] != _sweep():
        raise ValueError(f"the decisions are not those of {SWEEP}")
    return [*exits, *_scripted(run, exits)]


def _sweep() -> list[tuple[str, dict[str, Any]]]:
    return [
        (rule["extractor"], {"threshold": t})
        for rule in json.loads(SWEEP.read_text())["rules"]
        for t in rule["threshold"]
    ]


def clear_prefixes(prefixes: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Those whose trial answer BF16 rounding does not change. Raises if they are too few."""
    clear = [p for p in prefixes if p["margin"] >= NEAR_TIE and p["trial_bf16"] == p["trial_fp32"]]
    if len(clear) < MIN_PREFIXES:
        raise ValueError(f"SPEC §8 asks for {MIN_PREFIXES} prefixes, and {len(clear)} are clear")
    return clear


def signal_levels(prefixes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The signal level of both means, on the prefixes whose trial answer is no near-tie."""
    sides = ("nanoinfer", "reference_bf16", "reference_fp32")
    clear = clear_prefixes(prefixes)
    return {"near_ties_left_out": len(prefixes) - len(clear)} | {
        name: signal_level([{s: p[s][policy] for s in sides} for p in clear], "probability")
        for name, policy in POLICY.items()
    }


def cue_difference(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Our geometric mean against the reference's on whole traces, where the text before the inducer
    is tokenized together with it. It explains the outcome level, and is no part of what must pass.
    """
    pairs = [
        (ours, theirs["avg2"])
        for t in traces
        for ours, theirs in zip(t["nanoinfer"], t["greedy"], strict=True)
    ]
    gaps = [abs(a - b) for a, b in pairs if a is not None]
    return {
        "cues": len(pairs),
        "cues_we_lack": len(pairs) - len(gaps),
        "mean_absolute_difference": math.fsum(gaps) / len(gaps),
    }


def report(run: Path, exits: Sequence[Exits], grades: Path, labels: Path) -> dict[str, Any]:
    """Both levels. Refuses anything less than SPEC §8 asks for, or results of other traces."""
    gated = [e for e in exits if e.gated]
    if [(e.extractor, e.params) for e in gated] != _sweep():
        raise ValueError(f"the decisions are not those of {SWEEP}")
    rows = common.outcomes(run, gated, grades, labels)
    scripted = [e for e in exits if not e.gated]
    signal = signal_levels(read_lines(run / "prefixes.jsonl"))
    passed = all(signal[name]["passed"] for name in POLICY)
    return {
        "signal_level": signal,
        "whole_traces": cue_difference(read_lines(run / "reference.jsonl")),
        "outcome_level": rows,
        "as_scripted": common.outcomes(run, scripted, grades, labels),
        "passed": passed and all(r["passed"] for r in rows),
    }


CHECK = common.Check(
    "edgeexit.fidelity.deer", __doc__, REPO, run_reference, FIDELITY_ROOT, read_exits, report
)

if __name__ == "__main__":
    raise SystemExit(common.main(CHECK))
