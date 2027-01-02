"""DEER's fidelity check (docs/SPEC.md §8), with a stand-in for the reference code."""

import json

import pytest
from tiny_tokenizer import tiny_tokenizer

from edgeexit.fidelity import common, deer
from edgeexit.manifest import file_sha256
from edgeexit.runspec.patterns import encode


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("transformers")
    return tiny_tokenizer(think_special=False)


def test_cues_are_cut_out_of_the_text_where_the_engine_has_its_checkpoints(tok):
    prompt = encode(tok, "<|user|>2+2?<|assistant|><think>\n")
    parts = ["Wait, é is 4.\n\n", "Wait", " no.", " Wait"]
    output = [i for p in parts for i in encode(tok, p)]
    ends = [sum(len(encode(tok, p)) for p in parts[:n]) for n in range(5)]
    cues = deer.reference_cues(tok, prompt, output, len(output) - 1)
    assert [c.position for c in cues][:2] == [0, ends[1]]
    assert cues[0].text == "<|user|>2+2?<|assistant|><think>\n"
    assert cues[1].text.endswith("<think>\nWait, é is 4.\n\n")
    # The space that is in the cue's own token stays in the text, as in the script.
    assert cues[2].text.endswith("Wait no. ")
    # A cue after the last exit is none.
    assert len(deer.reference_cues(tok, prompt, output, ends[1] - 1)) == 1


def config(name, threshold):
    return {"extractor": name, "params": {"threshold": threshold}}


def test_the_reference_exits_at_the_first_cue_above_the_threshold_within_its_limit():
    def trace(avg1, avg2):
        values = [{"avg1": a, "avg2": b} for a, b in zip(avg1, avg2, strict=True)]
        positions = [10 * (i + 1) for i in range(len(avg1))]
        return {"positions": positions, "greedy": values, "sampled": values[::-1]}

    t = trace([0.5, 0.95, 0.96], [0.4, 0.5, 0.97])
    assert deer.reference_exit(t, config("deer@1", 0.95)) == 30  # Not at 0.95 itself.
    assert deer.reference_exit(t, config("deer@1", 0.9)) == 20
    assert deer.reference_exit(t, config("deer_paper@1", 0.9)) == 30
    assert deer.reference_exit(t, config("deer_paper@1", 0.99)) is None
    assert deer.reference_exit(t, config("deer@1", 0.95), "sampled") == 10
    late = trace([0.1] * 10 + [0.99], [0.1] * 10 + [0.99])
    assert deer.reference_exit(late, config("deer@1", 0.9)) is None  # The script stops looking.
    assert deer.reference_exit(late, config("deer_paper@1", 0.9)) == 110


def prefix(ours, margin=1.0, bf16=(5, 6)):
    side = {"avg1": 0.8, "avg2": 0.7}
    return {
        "nanoinfer": {"avg1": ours, "avg2": 0.7},
        "reference_bf16": {k: v + 0.01 for k, v in side.items()},
        "reference_fp32": side,
        "margin": margin,
        "trial_bf16": list(bf16),
        "trial_fp32": [5, 6],
    }


def test_the_signal_level_leaves_out_near_ties_and_checks_both_means():
    got = deer.signal_levels([prefix(0.81)] * 30 + [prefix(0.1, margin=0.1)] * 5)
    assert got["near_ties_left_out"] == 5
    assert got["deer@1"]["passed"] and got["deer_paper@1"]["passed"]
    # Nor does a trial answer that the reference itself changes in BF16 widen the tolerance.
    other = prefix(0.8, bf16=(5, 7)) | {"reference_bf16": {"avg1": 0.1, "avg2": 0.1}}
    got = deer.signal_levels([prefix(0.9)] * 30 + [other])
    assert not got["deer@1"]["passed"] and got["deer_paper@1"]["passed"]
    with pytest.raises(ValueError, match="asks for 30"):
        deer.signal_levels([prefix(0.8)] * 20 + [prefix(0.8, margin=0.1)] * 20)


def write_lines(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_sampled_trials_are_reported_beside_the_check_and_do_not_decide_it(tmp_path, monkeypatch):
    high, low = {"avg1": 0.99, "avg2": 0.99}, {"avg1": 0.1, "avg2": 0.1}
    write_lines(
        tmp_path / "reference.jsonl",
        [
            {"query_id": q, "last_exit_pos": 100, "positions": [40], "greedy": [high]}
            | {"sampled": [low], "nanoinfer": [0.98]}
            for q in range(100)
        ],
    )
    write_lines(tmp_path / "prefixes.jsonl", [prefix(0.8)] * 30)
    files = {"reference.jsonl": file_sha256(tmp_path / "reference.jsonl")}
    (tmp_path / "results.json").write_text(
        json.dumps({"files": files, "signals": {"manifest_sha256": "s"}})
    )
    monkeypatch.setattr(
        common, "read_manifest", lambda *a, **k: {"inputs": [{"manifest_sha256": "s"}]}
    )
    sweep = deer._sweep()
    write_lines(
        tmp_path / "configs.jsonl",
        [
            {"config": i, "extractor": name, "exit_suffix_id": 0, "params": params}
            for i, (name, params) in enumerate(sweep)
        ],
    )
    write_lines(
        tmp_path / "decisions.jsonl",
        [{"query_id": q, "config": i, "exit_pos": 40} for i in range(6) for q in range(100)],
    )
    exits = deer.read_exits(tmp_path, tmp_path, tmp_path)
    assert len(exits) == 12
    assert exits[0].reference[0] == 40 and exits[6].reference[0] is None

    def outcomes(run, exits, grades, labels):
        return [{"passed": e.reference == e.ours} for e in exits]

    monkeypatch.setattr(common, "outcomes", outcomes)
    got = deer.report(tmp_path, exits, tmp_path, tmp_path)
    assert got["passed"] and len(got["outcome_level"]) == 6
    assert not any(r["passed"] for r in got["as_scripted"])
    assert got["whole_traces"]["mean_absolute_difference"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="deer_fidelity"):
        deer.report(tmp_path, exits[1:], tmp_path, tmp_path)
    # Another sweep is refused before the exit answers are generated, not after.
    configs = (tmp_path / "configs.jsonl").read_text().splitlines(keepends=True)
    (tmp_path / "configs.jsonl").write_text("".join(configs[:5]))
    with pytest.raises(ValueError, match="deer_fidelity"):
        deer.read_exits(tmp_path, tmp_path, tmp_path)


STAND_IN = """
import math
import nltk
from vllm import LLM, SamplingParams
from vllm.outputs import CompletionOutput


def calculate_average_max_prob_from_logprobs(logprobs_list, policy="avg2"):
    found = [list(x.values())[0].logprob for x in logprobs_list[1:]]
    if policy == "avg1":
        return sum(math.exp(x) for x in found) / len(found)
    return math.exp(sum(found) / len(found))
"""


def test_trials_that_share_a_cache_are_those_of_each_prefix_on_its_own(tok, tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    (tmp_path / "vllm-deer.py").write_text(STAND_IN)
    reference = deer.import_reference(tmp_path)
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(
        transformers.Qwen2Config(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()
    prompt = encode(tok, "2+2?<think>\n")
    output = [i for p in ("It is 4.\n\n", "Wait", ", 4.\n\n", "Wait") for i in encode(tok, p)]
    cues = deer.reference_cues(tok, prompt, output, len(output) - 1)
    assert len(cues) == 2
    shared, generator = deer.Trials(model, tok), torch.Generator().manual_seed(0)
    for cue in cues:
        ids = encode(tok, cue.text + deer.INDUCER)
        trial = shared.decode(ids)
        shared.decode(ids, generator)  # It leaves no trace in the next one.
        want, logprobs = [], []
        with torch.inference_mode():
            while len(want) < 20 and not any(s in tok.decode(want) for s in deer.STOPS):
                if want and want[-1] == tok.eos_token_id:
                    break
                p = torch.log_softmax(model(torch.tensor([[*ids, *want]])).logits[0, -1], -1)
                want.append(int(p.argmax()))
                logprobs.append(float(p.max()))
        assert trial.ids == want
        assert trial.logprobs == pytest.approx(logprobs, abs=1e-4)
        mean = sum(2.718281828**x for x in logprobs[1:]) / (len(want) - 1)
        assert deer.confidence(reference, trial, "avg1") == pytest.approx(mean, abs=1e-4)
    assert deer.confidence(reference, deer.Trial([1], [0.0], 1.0), "avg1") == 0.0
