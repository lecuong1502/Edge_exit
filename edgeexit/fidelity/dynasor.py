"""Fidelity check of Dynasor-CoT against its reference code (docs/SPEC.md §8, issue #28).

Dynasor-CoT: Y. Fu, J. Chen, Y. Zhuang, Z. Fu, I. Stoica, H. Zhang. Reasoning Without Self-Doubt:
More Efficient Chain-of-Thought Through Certainty Probing. ICLR 2025 Workshop FM-Wild; and Y. Fu et
al. Efficiently Scaling LLM Reasoning Programs with Certaindex. arXiv:2412.20993. Reference code:
hao-ai-lab/Dynasor (MIT) at ``REFERENCE_COMMIT``, ``dynasor/core/cot.py``. Give a checkout of your
own with ``--code``.

    uv run --group ml python -m edgeexit.fidelity.dynasor reference --code DIR --signals DIR
    uv run --group ml python -m edgeexit.fidelity.dynasor requests --code DIR --run RUN \\
        --decisions DIR --out FILE
    uv run --group ml python -m edgeexit.fidelity.dynasor report --code DIR --run RUN \\
        --decisions DIR --grades data/grades/RUN --labels data/labels/RUN

The steps are those of ``edgeexit.fidelity.deer``, with a run directory
``data/fidelity/dynasor/<run-id>/`` and the sweep ``configs/sweeps/dynasor_fidelity.json``. A
``reference`` run that was interrupted after its prefixes goes on with ``--out RUN``.

The reference's whole loop, ``openai_chat_completion_stream()``, is called as it is. It talks to a
model through a client, and ``StoredTrace`` is that client: it plays the stored trace back, 64
tokens at a time, and answers a probe with text that the model samples. ``reference`` first runs the
loop once per trace to get every probe, and for that one pass its answer comparison always says no,
so that it goes to the end. ``requests`` and ``report`` run the unchanged loop on the stored probes
for each k. What differs from a run of the script:
- HF Transformers runs the model, in BF16, instead of a server;
- the probes draw the random numbers of our sampler (``edgeexit.oracle.sampling``) for the same
  checkpoint. They have the script's distribution, and the two sides differ by what their methods
  do, not by luck. The script gives no seed;
- the trace ends at the last position where a method can exit. The script also probes the answer
  after ``</think>``;
- ``latex2sympy2`` is stood in for by ``latex2sympy2_extended``, its fork, which math-verify brings
  along. The original needs an ANTLR version that math-verify cannot use;
- its comparison of two answers has a time limit, 10 seconds, and counts as different after it.

Its servers (such as ``dynasor/cli/vllm_server.py``) are not what we compare with: their
``should_early_exit()`` ends in ``return True``, so they exit at the first probe without a
hesitation word once there are k, whether or not the answers agree.

Offline only: this module never runs on a measured path (ADR-0002). The stopping rule that the
project uses stays in ``exitrules`` (ADR-0004); the reference's is the reference's own code.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib
import io
import itertools
import json
import multiprocessing
import resource
import sys
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple
from unittest import mock

from edgeexit.analysis.accuracy import read_run
from edgeexit.analysis.curves import read_lines
from edgeexit.eval.grade import grade_text
from edgeexit.fidelity import common
from edgeexit.fidelity.common import (
    MIN_PREFIXES,
    PREFIX_QUERIES,
    SETUP,
    Exits,
    Prefixes,
    check_checkout,
    choose_prefixes,
    input_dir,
    write_lines,
)
from edgeexit.manifest import read_manifest, repo_commit
from edgeexit.paths import CONFIG_DIR, DATA_DIR
from edgeexit.runspec.build import RunSpec, read_runspec
from edgeexit.runspec.patterns import encode

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase

    from edgeexit.oracle.sampling import SamplingParams

REPO = "hao-ai-lab/Dynasor"
REFERENCE_COMMIT = "0d2f1b93a60e031cfc7fb43843d2b736b225960c"
FIDELITY_ROOT = DATA_DIR / "fidelity" / "dynasor"
SWEEP = CONFIG_DIR / "sweeps" / "dynasor_fidelity.json"
EXTRACTOR = "dynasor@1"

INTERVAL = 64
# In what the script says when it exits, before the answer.
EXIT_TEXT = "Oh, I have got the answer to the whole problem"

# Signal level: a sampled token is steady if it stays the same when its random number and top-p each
# move by this much. Where one is not, BF16 rounding alone can change the probe, and its prefix is
# left out, as are those where the reference's own probes in BF16 and FP32 differ.
NEAR_TIE = 0.02
# Prefixes per query: with a usable answer on our side, and without. So many of those that are left
# must have one on the reference's.
WITH_ANSWER, WITHOUT_ANSWER = 2, 1
MIN_WITH_ANSWER = 15

# The limits of one call of the script's math_equal().
EQUAL_SECONDS = 10.0
EQUAL_BYTES = 8 * 2**30


def load_reference(code: Path) -> Any:
    """The reference's ``dynasor/core/cot.py``, at the pinned commit."""
    check_checkout(code, REPO, REFERENCE_COMMIT)
    cot, evaluator = import_reference(code)
    cot.limited_equal = LimitedEqual(code)
    # The same pairs come back in every window and for every k.
    evaluator.math_equal = functools.cache(cot.limited_equal)
    return cot


def import_reference(code: Path) -> tuple[Any, Any]:
    """The reference's ``cot`` and ``evaluator`` modules. They do not stay in ``sys.modules``."""
    import latex2sympy2_extended

    # word2number is for a function that nothing here calls.
    stubs = {
        "latex2sympy2": types.SimpleNamespace(latex2sympy=latex2sympy2_extended.latex2sympy),
        "word2number": types.SimpleNamespace(w2n=None),
    }
    with (
        mock.patch.dict(sys.modules, stubs),
        mock.patch.object(sys, "path", [str(code), *sys.path]),
    ):
        for name in [m for m in sys.modules if m.split(".")[0] == "dynasor"]:
            del sys.modules[name]
        evaluator = importlib.import_module("dynasor.core.evaluator")
        cot = importlib.import_module("dynasor.core.cot")
    return cot, evaluator


class LimitedEqual:
    """The script's ``math_equal()`` in a process of its own, with a time limit.

    It gives a model's text to sympy without one, and an answer such as ``9^{9^{9}}`` never returns.
    A pair that reaches the limit counts as different, and is kept in ``cut_off``.
    """

    def __init__(self, code: Path, seconds: float = EQUAL_SECONDS):
        self.code, self.seconds = code, seconds
        self.cut_off: list[tuple[str, str]] = []
        self.worker: Any = None
        self.pipe: Any = None

    def __call__(self, a: str, b: str) -> bool:
        if self.worker is None:
            self._start()
        self.pipe.send((a, b))
        if self.pipe.poll(self.seconds):
            try:
                equal, error = self.pipe.recv()
            except EOFError:  # It died, out of memory in C code for example.
                self._stop()
            else:
                if error is None:
                    return equal
                if not isinstance(error, MemoryError):
                    raise error
        else:
            self._stop()
        self.cut_off.append((a, b))
        print(f"comparison cut off, taken as different: {a!r}, {b!r}", file=sys.stderr, flush=True)
        return False

    def _start(self) -> None:
        # Not a fork: this process may use CUDA.
        context = multiprocessing.get_context("spawn")
        self.pipe, theirs = context.Pipe()
        self.worker = context.Process(target=_compare, args=(self.code, theirs), daemon=True)
        self.worker.start()
        theirs.close()  # So that the end of the worker is the end of the pipe.
        try:
            self.pipe.recv()  # Its start does not count.
        except EOFError:
            self._stop()
            raise RuntimeError("the process that compares answers did not start") from None

    def _stop(self) -> None:
        self.worker.kill()
        self.worker.join()
        self.pipe.close()
        self.worker = self.pipe = None


def _compare(code: Path, pipe: Any) -> None:
    """The process of ``LimitedEqual``: says that it is ready, then answers pair after pair."""
    resource.setrlimit(resource.RLIMIT_AS, (EQUAL_BYTES, EQUAL_BYTES))
    _, evaluator = import_reference(code)
    pipe.send(None)
    with contextlib.suppress(EOFError):  # The other side has ended.
        while True:
            a, b = pipe.recv()
            try:
                result = bool(evaluator.math_equal(a, b)), None
            except Exception as error:
                result = False, error
            pipe.send(result)


class StoredTrace:
    """What the script takes for its OpenAI client: a trace that is already there.

    ``text(a, b)`` is the text of output tokens a to b, and ``probe(position, prompt, settings)``
    the text of a probe after the first ``position`` ones.
    """

    def __init__(
        self,
        last_exit_pos: int,
        text: Callable[[int, int], str],
        probe: Callable[[int, str, Mapping[str, Any]], str],
    ):
        self.last, self.text, self.probe = last_exit_pos, text, probe
        self.start = self.done = 0  # The output tokens before the last request, and with it.
        self.finished = False
        self._probe_is_next = False

    @property
    def completions(self) -> StoredTrace:
        # Not an attribute: a cycle would keep the KV cache behind ``probe`` after the trace.
        return self

    def create(self, *, model: str, prompt: str, stream: bool, **settings: Any) -> Iterator[Any]:
        """The script asks in turns for the next tokens, and for a probe before them."""
        if not stream:
            raise ValueError("the script streams")
        if self._probe_is_next:
            self._probe_is_next = False
            return self._probe(self.start, prompt, settings)
        self._probe_is_next = True
        self.start = self.done
        self.done = min(self.start + settings["max_tokens"], self.last)
        self.finished = self.start + settings["max_tokens"] > self.last
        return iter([_chunk(self.text(self.start, self.done), self.finished)])

    def _probe(self, position: int, prompt: str, settings: Mapping[str, Any]) -> Iterator[Any]:
        # Not before the script reads it, which it does not at the end of the trace.
        yield _chunk(self.probe(position, prompt, settings), False)


def _chunk(text: str, finished: bool) -> Any:
    reason = "stop" if finished else "length"
    return types.SimpleNamespace(choices=[types.SimpleNamespace(text=text, finish_reason=reason)])


def run_script(cot: Any, prompt: str, trace: StoredTrace, k: int) -> int | None:
    """The script's loop on one trace: the output tokens it lets through before it exits, or None
    if it does not exit."""
    with contextlib.redirect_stdout(io.StringIO()):
        said = list(
            cot.openai_chat_completion_stream(
                client=trace,
                model="",
                prompt=prompt,
                max_tokens=trace.last + 2 * INTERVAL,
                dynasor_saving_effort=(k, INTERVAL),
            )
        )
    if trace.finished:
        return None
    if EXIT_TEXT not in said[-1]:
        raise ValueError("the script stopped before the end of the trace without an exit")
    return trace.done


def reference_exit(cot: Any, trace: Mapping[str, Any], config: Mapping[str, Any]) -> int | None:
    """Where the script exits on one record of reference.jsonl."""
    probes = dict(zip(trace["positions"], trace["probes"], strict=True))
    stored = StoredTrace(
        trace["last_exit_pos"], lambda a, b: "x" * (b - a), lambda p, *_: probes[p]
    )
    return run_script(cot, "", stored, config["params"]["k"])


def text_between(tok: PreTrainedTokenizerBase, output: Sequence[int], a: int, b: int) -> str:
    """The text that a server would stream for output tokens a to b: a character that is cut in half
    at the end comes with the next ones."""

    def upto(n: int) -> str:
        return tok.decode(list(output[:n]), skip_special_tokens=True).rstrip("\ufffd")

    return upto(b)[len(upto(a)) :]


class Probe(NamedTuple):
    ids: list[int]
    text: str
    steady: bool


class Probes:
    """Sampled probes after growing prefixes of one trace, with our sampler's random numbers."""

    def __init__(
        self,
        model: Any,
        tok: PreTrainedTokenizerBase,
        header: Mapping[str, Any],
        *,
        seed: int,
        query_id: int,
        prompt_tokens: int,
    ):
        prompt = probe_prompt(header)
        self.prefixes, self.tok = Prefixes(model), tok
        self.seed, self.query_id, self.prompt_tokens = seed, query_id, prompt_tokens
        self.variant, self.inserted = prompt["variant"], len(prompt["ids"])
        self.kind = header["branch_kind_codes"]["probe"]
        self.eos_ids = set(header["eos_ids"])

    def decode(
        self,
        ids: Sequence[int],
        position: int,
        params: SamplingParams,
        max_tokens: int,
        check_steady: bool = False,
    ) -> Probe:
        """The probe at ``position``, after ``ids``: everything up to and with the probe prompt."""
        from edgeexit.oracle import sampling

        before = self.prompt_tokens + position
        branch = sampling.side_branch_id(
            kind=self.kind, variant=self.variant, replica=0, fork_pos=before - 1
        )
        found: list[int] = []
        firm = True
        while len(found) < max_tokens and not (found and found[-1] in self.eos_ids):
            logits = self.prefixes.logits([*ids, *found])
            at = before + self.inserted + len(found)
            u = sampling.uniform(self.seed, self.query_id, branch, at)
            token = sampling.draw(logits, params, u).token
            if check_steady:
                firm = firm and steady(logits, params, u, token)
            found.append(token)
        return Probe(found, self.tok.decode(found, skip_special_tokens=True), firm)


def probe_prompt(header: Mapping[str, Any]) -> dict[str, Any]:
    return next(p for p in header["probe_prompts"] if p["name"] == "dynasor.probe")


def steady(logits: torch.Tensor, params: SamplingParams, u: float, token: int) -> bool:
    from edgeexit.oracle.sampling import draw

    def moved(by_top_p: float, by_u: float) -> int:
        near = dataclasses.replace(params, top_p=min(params.top_p + by_top_p, 1.0))
        return draw(logits, near, min(max(u + by_u, 0.0), 1.0 - 2**-24)).token

    return all(moved(*by) == token for by in itertools.product((-NEAR_TIE, NEAR_TIE), repeat=2))


def usable_answer(cot: Any, text: str) -> str:
    """The answer of a probe, or "" if the script does not count it."""
    if any(word in text.lower() for word in cot.uncertain_words):
        return ""
    return str(cot.obtain_answer(text))


def answer_text(cot: Any, tok: PreTrainedTokenizerBase, ids: Sequence[int]) -> str:
    """The text of an answer that we store as tokens.

    Its closing token may be left out along with braces of the answer's own (docs/SPEC.md §6.4).
    More braces than any answer needs put those back, and the script's function cuts the rest off.
    """
    return str(cot.obtain_answer(tok.decode(list(ids)) + "}" * 64)) if ids else ""


def same_text(a: str, b: str) -> bool:
    """Spaces around an answer mean nothing to the script, and we can lose one with the brace."""
    return a.strip() == b.strip()


def comparisons(
    cot: Any, answers: Sequence[Sequence[int]], texts: Sequence[str], ks: Sequence[int]
) -> dict[str, dict[str, int]]:
    """How often three ways to compare answers find the last k equal, by k.

    ``runs`` counts the checkpoints whose last k answers are all usable, so that the comparison is
    what decides; the others, those that each way finds equal: token IDs (ours, ADR-0006), text, and
    the script's own, which also takes equal mathematics for equal. This counts how the comparisons
    differ (ADR-0006) and decides no exit: that is ``exitrules::KIdentical`` (ADR-0004).
    """
    out = {}
    for k in ks:
        runs = [
            (answers[i - k : i], texts[i - k : i])
            for i in range(k, len(answers) + 1)
            if all(answers[i - k : i])
        ]
        out[str(k)] = {
            "runs": len(runs),
            "ids": sum(all(a == ids[0] for a in ids) for ids, _ in runs),
            "text": sum(all(same_text(t, text[0]) for t in text) for _, text in runs),
            "script": sum(bool(cot.eqaul_group(list(text))) for _, text in runs),
        }
    return out


def prefix_positions(ours: Mapping[int, Sequence[int]], prompt_tokens: int) -> list[int]:
    """Checkpoints with and without a usable answer of ours, so that both are compared."""
    return sorted(
        p
        for usable, count in ((True, WITH_ANSWER), (False, WITHOUT_ANSWER))
        for p in choose_prefixes(
            [p for p, v in ours.items() if bool(v) == usable], prompt_tokens, count
        )
    )


def collect_probes(
    cot: Any,
    tok: PreTrainedTokenizerBase,
    prompt: str,
    output: Sequence[int],
    last_exit_pos: int,
    probes: Probes,
    suffix: str,
) -> dict[int, str]:
    """The text of every probe that the script makes on one trace, by position."""
    from edgeexit.oracle.sampling import SamplingParams

    found: dict[int, str] = {}

    def probe(position: int, text: str, settings: Mapping[str, Any]) -> str:
        if text != prompt + text_between(tok, output, 0, position) + suffix:
            raise ValueError("the script's prompt is not the trace's text and our probe prompt")
        params = SamplingParams(settings["temperature"], settings["top_p"])
        ids = encode(tok, text)
        found[position] = probes.decode(ids, position, params, settings["max_tokens"]).text
        return found[position]

    trace = StoredTrace(last_exit_pos, lambda a, b: text_between(tok, output, a, b), probe)
    with mock.patch.object(cot, "eqaul_group", lambda answers: False):  # To the trace's end.
        run_script(cot, prompt, trace, 1)
    return found


def run_reference(code: Path, signals: Path, queries: int, root: Path, command: str) -> Path:
    import torch
    from transformers import AutoTokenizer

    from edgeexit.oracle.sampling import SamplingParams

    cot = load_reference(code)
    manifest = read_manifest(signals, kind="signals", expect=SETUP)
    traces_dir = input_dir(manifest, "traces")
    spec: RunSpec = read_runspec(input_dir(manifest, "runspec"))
    prompts = {q["query_id"]: q["prompt_ids"] for q in spec.queries}
    suffix = probe_prompt(spec.header)
    words = next(s for s in spec.header["stop_strings"] if s["name"] == "dynasor.hesitation")
    if words["strings"] != cot.uncertain_words:
        raise ValueError("the run spec's hesitation words are not those of the script")
    settings = spec.header["sampling"]["probe"]
    params = SamplingParams(settings["temperature"], settings["top_p"], settings["top_k"])
    limit = settings["max_new_tokens"]
    ours = {
        r["query_id"]: dict(zip(r["positions"], r["values"], strict=True))
        for r in read_lines(signals / "signals" / f"{EXTRACTOR}.jsonl")
    }
    index = read_lines(signals / "trace_index.jsonl")[:queries]
    outputs = {t["query_id"]: t["output_ids"] for t in read_lines(traces_dir / "traces.jsonl")}
    tok = AutoTokenizer.from_pretrained(manifest["model_id"], revision=manifest["model_revision"])
    commit = repo_commit()
    resumed = (root / "prefixes.jsonl").exists()
    if (root / "results.json").exists():
        raise ValueError(f"{root} is a complete run")
    out = root if resumed else root / f"dynasor-{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}"
    out.mkdir(parents=True, exist_ok=resumed)

    def probes(model: Any, query_id: int, seed: int) -> Probes:
        n = len(prompts[query_id])
        return Probes(model, tok, spec.header, seed=seed, query_id=query_id, prompt_tokens=n)

    def run_prefixes() -> list[dict[str, Any]]:
        model = common.load_model(manifest, torch.bfloat16, "cuda")
        prefixes = []
        for t in index[:PREFIX_QUERIES]:
            q, seed = t["query_id"], t["seed"]
            trace_probes = probes(model, q, seed)
            for p in prefix_positions(ours[q], len(prompts[q])):
                ids = [*prompts[q], *outputs[q][:p], *suffix["ids"]]
                probe = trace_probes.decode(ids, p, params, limit)
                prefixes.append(
                    {
                        "query_id": q,
                        "seed": seed,
                        "position": p,
                        "ids": ids,
                        "nanoinfer": answer_text(cot, tok, ours[q][p]),
                        "reference_bf16": usable_answer(cot, probe.text),
                        "probe_bf16": probe.ids,
                    }
                )
        # FP32 runs on the CPU, and comes first: it says if there is a check.
        del model, trace_probes
        torch.cuda.empty_cache()

        model = common.load_model(manifest, torch.float32, "cpu")
        for i, prefix in enumerate(prefixes):
            probe = probes(model, prefix["query_id"], prefix["seed"]).decode(
                prefix.pop("ids"), prefix["position"], params, limit, check_steady=True
            )
            prefix["reference_fp32"] = usable_answer(cot, probe.text)
            prefix |= {"probe_fp32": probe.ids, "steady": probe.steady}
            print(f"[{i + 1}/{len(prefixes)}] FP32 prefix", flush=True)
        return prefixes

    if resumed:
        prefixes = read_lines(out / "prefixes.jsonl")
        expected = [
            (t["query_id"], p, answer_text(cot, tok, ours[t["query_id"]][p]))
            for t in index[:PREFIX_QUERIES]
            for p in prefix_positions(ours[t["query_id"]], len(prompts[t["query_id"]]))
        ]
        if [(x["query_id"], x["position"], x["nanoinfer"]) for x in prefixes] != expected:
            raise ValueError(f"{out} compares other signals than {signals}")
    else:
        prefixes = run_prefixes()
        write_lines(out / "prefixes.jsonl", prefixes)
    clear_prefixes(prefixes)  # Before the long pass: raises if too few are left.

    model = common.load_model(manifest, torch.bfloat16, "cuda")
    ks = [config["k"] for _, config in _sweep()]
    done = finished_records(out / "reference.jsonl")
    write_lines(out / "reference.jsonl", done)
    with open(out / "reference.jsonl", "a") as f:
        for i, t in enumerate(index):
            q, last = t["query_id"], t["last_exit_pos"]
            texts = {p: answer_text(cot, tok, v) for p, v in ours[q].items()}
            compared = comparisons(cot, list(ours[q].values()), list(texts.values()), ks)
            if i < len(done):
                same = {"query_id": q, "last_exit_pos": last, "comparisons": compared}
                same["nanoinfer"] = [texts.get(p) for p in done[i]["positions"]]
                if done[i] != done[i] | same:
                    raise ValueError(f"{out} compares other signals than {signals}")
                continue
            prompt = tok.decode(prompts[q], skip_special_tokens=False)
            if encode(tok, prompt) != list(prompts[q]):
                raise ValueError("the prompt's text does not give its tokens back")
            trace_probes = probes(model, q, t["seed"])
            torch.cuda.empty_cache()  # The last trace's, in blocks of other sizes.
            found = collect_probes(cot, tok, prompt, outputs[q], last, trace_probes, suffix["text"])
            record = {
                "query_id": q,
                "last_exit_pos": last,
                "positions": list(found),
                "probes": list(found.values()),
                "answers": [usable_answer(cot, text) for text in found.values()],
                # Ours at the same places, or null where we have no checkpoint.
                "nanoinfer": [texts.get(p) for p in found],
                "comparisons": compared,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(index)}] query {q}: {len(found)} probes", flush=True)
    results = common.results(out, command, commit, REFERENCE_COMMIT, signals, manifest)
    results |= {"near_tie": NEAR_TIE, "comparisons_cut_off": cot.limited_equal.cut_off}
    if resumed:  # These are from the commit in the run ID, the rest from nanoinfer_commit.
        results["resumed_after"] = {"prefixes": len(prefixes), "traces": len(done)}
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return out


def finished_records(path: Path) -> list[dict[str, Any]]:
    """The records that an interrupted run wrote whole."""
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    return [json.loads(line) for line in lines if line.endswith("\n")]


def read_exits(code: Path, run: Path, decisions: Path) -> list[Exits]:
    exits = common.read_exits(
        functools.partial(reference_exit, load_reference(code)), run, decisions
    )
    _require_sweep(exits)
    return exits


def _sweep() -> list[tuple[str, dict[str, Any]]]:
    return [
        (rule["extractor"], {"k": k})
        for rule in json.loads(SWEEP.read_text())["rules"]
        for k in rule["k"]
    ]


def _require_sweep(exits: Sequence[Exits]) -> None:
    if [(e.extractor, e.params) for e in exits] != _sweep():
        raise ValueError(f"the decisions are not those of {SWEEP}")


def clear_prefixes(prefixes: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Those whose probe BF16 rounding does not change. Raises if they are too few."""
    clear = [p for p in prefixes if p["steady"] and p["probe_bf16"] == p["probe_fp32"]]
    if len(clear) < MIN_PREFIXES:
        raise ValueError(f"SPEC §8 asks for {MIN_PREFIXES} prefixes, and {len(clear)} are clear")
    answers = sum(p["reference_fp32"] != "" for p in clear)
    if answers < MIN_WITH_ANSWER:
        raise ValueError(f"SPEC §8 asks for {MIN_WITH_ANSWER} answers, and there are {answers}")
    return clear


def signal_level(prefixes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """An answer has no distance, so the tolerance lies in which prefixes count: where BF16 rounding
    cannot change the probe, every answer must be the reference's."""
    clear = clear_prefixes(prefixes)
    fields = ("query_id", "position", "nanoinfer", "reference_fp32")
    different = [p for p in clear if not same_text(p["nanoinfer"], p["reference_fp32"])]
    return {
        "near_ties_left_out": len(prefixes) - len(clear),
        "prefixes": len(clear),
        "with_an_answer": sum(p["reference_fp32"] != "" for p in clear),
        "different": [{f: p[f] for f in fields} for p in different],
        "passed": not different,
    }


def whole_traces(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Our answers against the reference's where both probe, with its own tokenization of the text.
    It explains the outcome level, and is no part of what must pass."""
    pairs = [
        (ours, theirs)
        for t in traces
        for ours, theirs in zip(t["nanoinfer"], t["answers"], strict=True)
        if ours is not None
    ]
    return {
        "probes": len(pairs),
        "same_text": sum(same_text(a, b) for a, b in pairs),
        "usable": sum(a != "" for a, _ in pairs),
        "usable_reference": sum(b != "" for _, b in pairs),
    }


def answer_comparison(traces: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The disagreement rate that ADR-0006 asks for, on our own answers over all traces.

    Equal token IDs have equal text, and equal text is equal for the script, so the counts differ by
    the runs on which two ways disagree.
    """
    out = []
    for k in traces[0]["comparisons"]:
        by_trace = [t["comparisons"][k] for t in traces]
        total = {name: sum(c[name] for c in by_trace) for name in by_trace[0]}
        disagree = {
            f"ids_disagree_with_{other}_percent": 100
            * (total[other] - total["ids"])
            / max(total["runs"], 1)
            for other in ("text", "script")
        }
        out.append({"k": int(k)} | total | disagree)
    return out


def without_lag(traces: Sequence[Mapping[str, Any]], exits: Exits) -> float:
    """The reference's reduction if it exited at the probe that decides, as we do."""
    length = {t["query_id"]: t["last_exit_pos"] for t in traces}
    kept = sum(length[q] if p is None else p - INTERVAL for q, p in exits.reference.items())
    return 100 * (1 - kept / sum(length[q] for q in exits.reference))


def reference_answers(
    traces: Sequence[Mapping[str, Any]],
    exits: Exits,
    correct: Mapping[tuple[int, int, int], bool],
    queries: Mapping[int, Mapping[str, Any]],
) -> dict[str, int]:
    """The script prints the answer that its probes agree on, where we let the model write one. How
    many of each are correct, over the reference's exits."""
    by_query = {t["query_id"]: t for t in traces}
    ended = {q: p for q, p in exits.reference.items() if p is not None}
    printed = 0
    for q, p in ended.items():
        t = by_query[q]
        answer = t["answers"][t["positions"].index(p - INTERVAL)]
        final = f"\\boxed{{{answer}}}"
        printed += grade_text(queries[q], "", final, finished=True)["correct"]
    return {
        "exits": len(ended),
        "correct_printed": printed,
        "correct_generated": sum(correct[q, p, exits.exit_suffix_id] for q, p in ended.items()),
    }


def report(run: Path, exits: Sequence[Exits], grades: Path, labels: Path) -> dict[str, Any]:
    """Both levels. Refuses anything less than SPEC §8 asks for, or results of other traces."""
    _require_sweep(exits)
    rows = common.outcomes(run, exits, grades, labels)
    traces = read_lines(run / "reference.jsonl")
    signals = Path(json.loads((run / "results.json").read_text())["signals"]["path"])
    spec = read_runspec(input_dir(read_manifest(signals, kind="signals"), "runspec"))
    queries = {q["query_id"]: q for q in spec.queries}
    correct = {
        (x["query_id"], x["position"], x["exit_suffix_id"]): x["correct"]
        for x in read_run(labels, "labels")["labels"]
    }
    for row, e in zip(rows, exits, strict=True):
        row["reduction_reference_without_lag"] = without_lag(traces, e)
        row["reference_answers"] = reference_answers(traces, e, correct, queries)
    signal = signal_level(read_lines(run / "prefixes.jsonl"))
    return {
        "signal_level": signal,
        "whole_traces": whole_traces(traces),
        "answer_comparison": answer_comparison(traces),
        "outcome_level": rows,
        "passed": signal["passed"] and all(r["passed"] for r in rows),
    }


CHECK = common.Check(
    "edgeexit.fidelity.dynasor", __doc__, REPO, run_reference, FIDELITY_ROOT, read_exits, report
)

if __name__ == "__main__":
    raise SystemExit(common.main(CHECK))
