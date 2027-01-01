"""EAT's fidelity check (docs/SPEC.md §8), with a stand-in for the reference code."""

import types

import pytest
from tiny_tokenizer import tiny_tokenizer

from edgeexit.fidelity import eat


@pytest.fixture(scope="module")
def tok():
    # As in the R1-Distill tokenizers, "<think>" is not skipped as a special token.
    return tiny_tokenizer(think_special=False)


def encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def test_lines_end_where_the_engine_has_its_checkpoints(tok):
    prompt = encode(tok, "<|user|>2+2?<|assistant|><think>\n")
    parts = ["So the total is 12.\n\n", "Wait.\n\n", "é is 4\nso 4.\n\n", "Done.\n"]
    output = [i for part in parts for i in encode(tok, part)]
    lines = eat.reference_lines(tok, prompt, output)
    ends = [sum(len(encode(tok, p)) for p in parts[: n + 1]) for n in range(4)]
    assert [line.position for line in lines] == ends
    assert lines[1].text.endswith("<think>\nSo the total is 12.\n\nWait.")
    assert lines[3].text.endswith("é is 4\nso 4.\n\nDone.")  # The last line loses its newline.


def test_empty_lines_are_no_checkpoints(tok):
    prompt = encode(tok, "<think>\n")
    output = [i for part in ("A.\n\n", "\n\n", "B.\n\n") for i in encode(tok, part)]
    lines = eat.reference_lines(tok, prompt, output)
    assert [line.text[-2:] for line in lines] == ["A.", "B."]
    assert lines[-1].position == len(output)


def test_the_reference_exits_one_checkpoint_early_and_does_not_count_the_first_as_warmup():
    asked = {}

    def choose_early_stop_point(entropy, timescale, threshold, min_distance):
        asked.update(n=len(entropy), alpha=timescale, delta=threshold, min_distance=min_distance)
        return 1 if threshold > 0.1 else -1

    code = types.SimpleNamespace(choose_early_stop_point=choose_early_stop_point)
    trace = {"positions": [10, 20, 30], "entropies": [1.0, 2.0, 3.0]}
    params = {"alpha": 0.2, "delta": 0.5, "from_first": True, "debias": False, "warmup": 26}
    assert eat.reference_exits(code, trace, params) == 20
    assert asked == {"n": 3, "alpha": 0.2, "delta": 0.5, "min_distance": 25}
    assert eat.reference_exits(code, trace, params | {"delta": 0.01}) is None
    with pytest.raises(ValueError, match="debias"):
        eat.reference_exits(code, trace, params | {"debias": True})


def test_prefixes_are_spread_over_the_checkpoints_that_fit():
    assert eat.choose_prefixes([10, 20, 30, 40, 5000], 100) == [20, 40]
    assert eat.choose_prefixes([10], 100) == [10]
    assert eat.choose_prefixes([5000], 100) == []


def prefix(ours, bf16=1.01, fp32=1.0):
    return {"nanoinfer": ours, "reference_bf16": bf16, "reference_fp32": fp32}


def test_the_signal_tolerance_is_four_times_the_references_own_bf16_gap():
    assert eat.signal_level([prefix(1.03)] * 30)["passed"]
    assert not eat.signal_level([prefix(1.05)] * 30)["passed"]
    # One wide gap of the reference excuses no error everywhere.
    wide = [prefix(1.0, bf16=2.0)] + [prefix(1.5)] * 29
    assert not eat.signal_level(wide)["passed"]
    with pytest.raises(ValueError, match="at least 30"):
        eat.signal_level([prefix(1.0)] * 29)


def test_whole_traces_are_compared_where_both_have_a_checkpoint():
    traces = [{"nanoinfer": [1.0, 2.0, None], "entropies": [1.5, 2.5, 9.0]}]
    got = eat.trace_difference(traces)
    assert got["checkpoints"] == 2
    assert got["mean_absolute_difference"] == pytest.approx(0.5)
    assert got["correlation"] == pytest.approx(1.0)


def test_the_bos_token_is_added_once():
    class Tokenizer:
        bos_token_id = 1

        def __call__(self, text, add_special_tokens):
            return {"input_ids": [1, 5] if add_special_tokens else [5]}

    assert eat._encode(Tokenizer(), "x") == [1, 5]


def test_the_outcome_level_allows_five_points_of_reduction_and_the_references_interval():
    full = [100] * 100
    reference = [eat.Outcome(50, i < 80) for i in range(100)]
    row = eat.outcome_level(reference, [eat.Outcome(54, i < 75) for i in range(100)], full)
    assert row["reduction_reference"] == pytest.approx(50)
    assert row["reduction"] == pytest.approx(46)
    low, high = row["accuracy_reference_ci95"]
    assert 70 <= low <= 74 and 86 <= high <= 90  # 80 +- 1.96 * 4.
    assert row["passed"]
    far = [eat.Outcome(56, i < 75) for i in range(100)]
    assert not eat.outcome_level(reference, far, full)["passed"]
    worse = [eat.Outcome(50, i < 60) for i in range(100)]
    assert not eat.outcome_level(reference, worse, full)["passed"]


def test_only_the_pinned_checkout_is_accepted(tmp_path):
    import subprocess

    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    git = ["git", "-C", tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    with pytest.raises(ValueError, match="xidulu/EAT"):
        eat.load_reference(tmp_path)


STAND_IN = """
import torch
from vllm import SamplingParams


def compute_entropy_ngram(model, tokenizer, context, N=10, K=20, kv_cache=None):
    ids = tokenizer(context, return_tensors="pt").to(model.device)["input_ids"]
    kept = kv_cache.get_seq_length()
    logits = model(ids[:, kept:], past_key_values=kv_cache).logits[0, -1].float()
    kv_cache.crop(kept)
    p = torch.softmax(logits / 0.6, -1)
    return float(-(p * p.log2()).sum())
"""


def test_the_cached_signal_is_that_of_each_prefix_on_its_own(tok, tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    (tmp_path / "generation_utils.py").write_text(STAND_IN)
    (tmp_path / "early_stopping_utils.py").write_text("")
    generation, _ = eat.import_reference(tmp_path)
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = transformers.Qwen2ForCausalLM(config).eval()
    output = [i for p in ("So the total is 12.\n\n", "Wait.\n\n", "4") for i in encode(tok, p)]
    with torch.inference_mode():
        lines = eat.reference_lines(tok, encode(tok, "2+2?<think>\n"), output)
        values = eat.reference_signal(generation, model, tok, lines)
        for line, value in zip(lines, values, strict=True):
            ids = tok(line.text + eat.REFERENCE_SUFFIX)["input_ids"]
            assert value == pytest.approx(eat.reference_entropy(generation, model, ids), abs=1e-5)
            p = torch.softmax(model(torch.tensor([ids])).logits[0, -1] / 0.6, -1)
            assert value == pytest.approx(float(-(p * p.log2()).sum()), abs=1e-5)
    assert len(lines) == 3
