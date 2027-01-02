"""Dynasor-CoT's fidelity check (docs/SPEC.md §8), with a stand-in for the reference code."""

import gc
import json
import types
import weakref

import pytest
from tiny_tokenizer import tiny_tokenizer

from edgeexit.fidelity import common, dynasor
from edgeexit.manifest import file_sha256
from edgeexit.runspec.patterns import encode

SUFFIX = "... **Final Answer** \\boxed{"


def obtain_answer(s):
    depth = 0
    for i, c in enumerate(s):
        depth += (c == "{") - (c == "}")
        if depth < 0:
            return s[:i]
    return ""


def equal(answers):
    """As the reference: equal mathematics is equal. Here, just one case of it."""
    return len({a.strip().replace("\\dfrac{14}{3}", "14/3") for a in answers}) == 1


def stream(client, model, prompt, max_tokens, dynasor_saving_effort):
    """The order of the reference's requests: a probe goes out with the request for the tokens after
    it, and is read after them."""
    k, chunk = dynasor_saving_effort
    answers, certain = [], []
    for _ in range(0, max_tokens, chunk):
        main = client.create(model=model, prompt=prompt, max_tokens=chunk, stream=True)
        probe = client.create(
            model=model,
            prompt=prompt + SUFFIX,
            max_tokens=20,
            stream=True,
            temperature=0.6,
            top_p=0.95,
        )
        (part,) = main
        yield part.choices[0].text
        prompt += part.choices[0].text
        if part.choices[0].finish_reason != "length":
            return
        text = "".join(c.choices[0].text for c in probe)
        answers.append(obtain_answer(text))
        certain.append(not any(w in text.lower() for w in cot.uncertain_words))
        last = answers[-k:]
        if cot.eqaul_group(last) and sum(a != "" for a in last) == k and sum(certain[-k:]) == k:
            yield f"{dynasor.EXIT_TEXT} {last[-1]}"
            return


cot = types.SimpleNamespace(
    uncertain_words=["wait", "no"],
    obtain_answer=obtain_answer,
    eqaul_group=equal,
    openai_chat_completion_stream=stream,
)


def trace(probes, last_exit_pos=1000):
    probes = probes + [""] * (last_exit_pos // 64 + 1 - len(probes))
    positions = [64 * i for i in range(len(probes))]
    return {"positions": positions, "probes": probes, "last_exit_pos": last_exit_pos}


def exit_at(t, k):
    return dynasor.reference_exit(cot, t, {"params": {"k": k}})


def test_the_script_exits_one_interval_after_the_probe_that_decides():
    assert exit_at(trace(["1}", "14/3}", "\\dfrac{14}{3}}"]), 2) == 192
    assert exit_at(trace(["4}", "4} I know", "4}", "4}"]), 2) == 256  # "know" holds "no".
    assert exit_at(trace(["4}", "", "4}", "", "4}"]), 2) is None
    # The last exit position is one where it can still exit, and one token less is not.
    assert exit_at(trace(["4}"] * 3, 192), 3) == 192
    assert exit_at(trace(["4}"] * 3, 191), 3) is None


def test_ways_to_compare_answers_are_counted_where_all_k_are_usable():
    ids = [[], [1, 2], [1, 2], [3], [4], []]
    texts = ["", "14/3", "14/3", " 14/3", "\\dfrac{14}{3}", ""]
    got = dynasor.comparisons(cot, ids, texts, [2, 3, 5])
    assert got["2"] == {"runs": 3, "ids": 1, "text": 2, "script": 3}
    assert got["3"] == {"runs": 2, "ids": 0, "text": 1, "script": 2}
    assert got["5"] == {"runs": 0, "ids": 0, "text": 0, "script": 0}
    rates = dynasor.answer_comparison([{"comparisons": got}, {"comparisons": got}])
    assert rates[0]["runs"] == 6
    assert rates[0]["ids_disagree_with_text_percent"] == pytest.approx(100 / 3)
    assert rates[0]["ids_disagree_with_script_percent"] == pytest.approx(200 / 3)
    assert rates[2]["ids_disagree_with_text_percent"] == 0


def prefix(ours="4", reference="4", steady=True, bf16=(5, 6)):
    return {"query_id": 0, "position": 64, "nanoinfer": ours, "reference_fp32": reference} | {
        "steady": steady,
        "probe_bf16": list(bf16),
        "probe_fp32": [5, 6],
    }


def test_the_signal_level_wants_every_answer_that_rounding_cannot_change():
    unclear = [prefix("3", steady=False), prefix("3", bf16=(5, 7))]
    got = dynasor.signal_level([prefix(" 4")] * 29 + [prefix("", "")] + unclear)
    assert got["passed"] and got["prefixes"] == 30 and got["near_ties_left_out"] == 2
    assert got["with_an_answer"] == 29
    got = dynasor.signal_level([prefix()] * 30 + [prefix("3")])
    assert not got["passed"] and got["different"][0]["nanoinfer"] == "3"
    with pytest.raises(ValueError, match="asks for 30"):
        dynasor.signal_level([prefix()] * 29 + unclear)


def test_empty_answers_alone_are_no_check():
    with pytest.raises(ValueError, match="asks for 15 answers"):
        dynasor.signal_level([prefix("", "")] * 40 + [prefix()] * 14)


EVALUATOR = """
import time
from latex2sympy2 import latex2sympy
from word2number import w2n


def math_equal(a, b):
    if a == "slow":
        time.sleep(60)
    if a == "big":
        bytearray(2**40)
    return a.strip() == b.strip()
"""


def test_a_comparison_that_never_ends_is_cut_off_and_the_next_one_works(tmp_path):
    core = tmp_path / "dynasor" / "core"
    core.mkdir(parents=True)
    for package in (core.parent, core):
        (package / "__init__.py").write_text("")
    (core / "evaluator.py").write_text(EVALUATOR)
    (core / "cot.py").write_text("from dynasor.core.evaluator import math_equal\n")
    equal_within = dynasor.LimitedEqual(tmp_path, seconds=1.0)
    assert equal_within("4", " 4") and not equal_within("4", "5")
    assert not equal_within("slow", "slow")
    assert equal_within("4", "4")
    assert not equal_within("big", "big")
    assert equal_within.cut_off == [("slow", "slow"), ("big", "big")]


def test_a_comparison_process_that_cannot_start_is_an_error_and_no_hang(tmp_path):
    with pytest.raises(RuntimeError, match="did not start"):
        dynasor.LimitedEqual(tmp_path)("4", "4")


def test_prefixes_are_chosen_with_and_without_an_answer():
    ours = {64 * i: [1] if i > 5 else [] for i in range(1, 11)}
    got = dynasor.prefix_positions(ours, prompt_tokens=10)
    assert [bool(ours[p]) for p in got] == [False, True, True]
    assert dynasor.prefix_positions({64: []}, prompt_tokens=10) == [64]


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("transformers")
    return tiny_tokenizer(think_special=False)


def test_stored_answers_get_back_the_braces_their_closing_token_held(tok):
    def text(s):
        return dynasor.answer_text(cot, tok, encode(tok, s))

    assert text("\\frac{1}{2") == "\\frac{1}{2}"  # Closed by "}}", which is left out whole.
    assert text("\\frac{1}{2}") == "\\frac{1}{2}"
    assert text("(1, 2)}") == "(1, 2)"  # A kept token, with its own closing brace.
    assert dynasor.answer_text(cot, tok, []) == ""


def test_probes_are_those_of_each_prefix_on_its_own_with_our_random_numbers(tok):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from edgeexit.oracle import sampling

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
    header = {
        "probe_prompts": [
            {"name": "a", "variant": 0, "ids": [1]},
            {"name": "dynasor.probe", "variant": 1, "ids": encode(tok, SUFFIX)},
        ],
        "branch_kind_codes": {"probe": 2},
        "eos_ids": [tok.eos_token_id],
    }
    prompt = "2+2?<think>\n"
    prompt_ids = encode(tok, prompt)
    output = encode(tok, "It is é 4.\n\n" * 20)
    last = 130
    assert len(output) > last
    run = dynasor.Probes(model, tok, header, seed=7, query_id=3, prompt_tokens=len(prompt_ids))
    got = dynasor.collect_probes(cot, tok, prompt, output, last, run, SUFFIX)
    assert list(got) == [0, 64]  # The chunk after the probe at 128 ends the trace.
    for p, text in got.items():
        before = tok.decode(output[:p], skip_special_tokens=True).rstrip("\ufffd")
        ids = encode(tok, prompt + before + SUFFIX)
        fork = len(prompt_ids) + p - 1
        branch = 1 << 63 | 2 << 56 | 1 << 48 | fork
        want = []
        while len(want) < 20 and tok.eos_token_id not in want:
            with torch.inference_mode():
                logits = model(torch.tensor([[*ids, *want]])).logits[0, -1]
            at = fork + 1 + len(encode(tok, SUFFIX)) + len(want)
            params = sampling.SamplingParams(0.6, 0.95)
            want.append(
                sampling.sample(
                    logits, params, seed=7, query_id=3, branch_id=branch, position=at
                ).token
            )
        assert text == tok.decode(want, skip_special_tokens=True), p
    assert cot.eqaul_group is equal  # Only that pass has no exit.

    # Two long traces' KV caches do not fit on the GPU, so the first must go with its trace.
    cache = weakref.ref(run.prefixes)
    gc.disable()
    try:
        del run
        assert cache() is None
    finally:
        gc.enable()


def test_an_interrupted_run_keeps_its_whole_records(tmp_path):
    path = tmp_path / "reference.jsonl"
    assert dynasor.finished_records(path) == []
    path.write_text('{"query_id": 0}\n{"query_id": 1}\n{"query')
    assert dynasor.finished_records(path) == [{"query_id": 0}, {"query_id": 1}]


def test_a_token_is_steady_if_no_boundary_is_near_its_random_number():
    torch = pytest.importorskip("torch")
    from edgeexit.oracle.sampling import SamplingParams, draw

    params = SamplingParams(1.0, 0.95)

    def steady(p, u):
        logits = torch.tensor(p).log()
        return dynasor.steady(logits, params, u, draw(logits, params, u).token)

    assert steady([0.5, 0.5], 0.3) and not steady([0.5, 0.5], 0.49)
    assert steady([0.999, 0.001], 0.999)  # Top-p leaves one token, whatever the number.
    assert not steady([0.94, 0.06], 0.95)  # Top-p can leave one token or two.


def write_lines(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_the_report_adds_what_the_lag_and_the_printed_answer_change(tmp_path, monkeypatch):
    sweep = dynasor._sweep()
    probes = ["1}", "4}", "4}", "4}"]
    counts = dynasor.comparisons(cot, [[1]] * 3, ["4"] * 3, [p["k"] for _, p in sweep])
    write_lines(
        tmp_path / "reference.jsonl",
        [
            trace(probes, 320)
            | {"query_id": q, "comparisons": counts}
            | {"answers": ["1", "4", "4", "4", "", ""], "nanoinfer": [None, "4", "4", "", "", None]}
            for q in range(100)
        ],
    )
    write_lines(tmp_path / "prefixes.jsonl", [prefix()] * 30)
    files = {"reference.jsonl": file_sha256(tmp_path / "reference.jsonl")}
    (tmp_path / "results.json").write_text(
        json.dumps({"files": files, "signals": {"manifest_sha256": "s", "path": "sig"}})
    )
    manifest = {"inputs": [{"manifest_sha256": "s"}]}
    monkeypatch.setattr(common, "read_manifest", lambda *a, **k: manifest)
    monkeypatch.setattr(dynasor, "read_manifest", lambda *a, **k: manifest)
    monkeypatch.setattr(dynasor, "load_reference", lambda code: cot)
    monkeypatch.setattr(dynasor, "input_dir", lambda *a: tmp_path)
    queries = [{"query_id": q, "gold_answer": "4", "meta": {}} for q in range(100)]
    monkeypatch.setattr(dynasor, "read_runspec", lambda d: types.SimpleNamespace(queries=queries))
    labels = [
        {"query_id": q, "position": p, "exit_suffix_id": 1, "correct": q < 60}
        for q in range(100)
        for p in (192, 256)
    ]
    monkeypatch.setattr(dynasor, "read_run", lambda *a: {"labels": labels})
    monkeypatch.setattr(
        common, "outcomes", lambda run, exits, *a: [{"passed": True} for _ in exits]
    )
    write_lines(
        tmp_path / "configs.jsonl",
        [
            {"config": i, "extractor": name, "exit_suffix_id": 1, "params": params}
            for i, (name, params) in enumerate(sweep)
        ],
    )
    write_lines(
        tmp_path / "decisions.jsonl",
        [{"query_id": q, "config": i, "exit_pos": 128} for i in range(4) for q in range(100)],
    )
    exits = dynasor.read_exits(tmp_path, tmp_path, tmp_path)
    assert [e.reference[0] for e in exits] == [192, 256, None, None]
    got = dynasor.report(tmp_path, exits, tmp_path, tmp_path)
    assert got["passed"]
    two = got["outcome_level"][0]
    assert two["reduction_reference_without_lag"] == pytest.approx(100 * (1 - 128 / 320))
    assert two["reference_answers"] == {
        "exits": 100,
        "correct_printed": 100,
        "correct_generated": 60,
    }
    assert got["outcome_level"][2]["reference_answers"]["exits"] == 0
    assert got["whole_traces"] == {
        "probes": 400,
        "same_text": 300,
        "usable": 200,
        "usable_reference": 300,
    }
    with pytest.raises(ValueError, match="dynasor_fidelity"):
        dynasor.report(tmp_path, exits[1:], tmp_path, tmp_path)
