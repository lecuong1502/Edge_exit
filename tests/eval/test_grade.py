"""Grading trace files: records joined by (query_id, seed), and pass@1 over seeds."""

import json

import pytest

pytest.importorskip("transformers")

from tiny_tokenizer import tiny_tokenizer  # noqa: E402

from edgeexit.eval.__main__ import main  # noqa: E402
from edgeexit.eval.grade import detokenize, grade_traces, split_text, summarize  # noqa: E402
from edgeexit.manifest import ManifestError, new_manifest, read_manifest, write_manifest  # noqa: E402

QUERIES = [
    {"query_id": 0, "source_id": "a", "prompt_ids": [1], "gold_answer": "4", "meta": {}},
    {
        "query_id": 1,
        "source_id": "b",
        "prompt_ids": [1],
        "gold_answer": "B",
        "meta": {"choices": {"A": "red", "B": "blue", "C": "green", "D": "grey"}},
    },
]
RIGHT = "Let me see.\n</think>\n\nSo \\boxed{4}."
OVERTHOUGHT = "The answer is 4. Wait, no.\n</think>\n\nSo \\boxed{5}."
CHOICE = "Hmm.\n</think>\n\n\\boxed{B}"
CUT_OFF = "So \\boxed{4}. Wait, let me check"  # never leaves the think block


@pytest.fixture(scope="module", params=[True, False], ids=["special", "plain"])
def tok(request):
    return tiny_tokenizer(think_special=request.param)


def record(tok, query_id, seed, text, finish="eos"):
    before, end, after = text.partition("</think>")
    head = tok.encode(before, add_special_tokens=False)
    tail = tok.encode(end + after, add_special_tokens=False)
    eos = [tok.eos_token_id] if finish == "eos" else []
    return {
        "query_id": query_id,
        "seed": seed,
        "output_ids": head + tail + eos,
        "sampled_logprobs": [0.0] * (len(head + tail + eos)),
        "finish_reason": finish,
        "think_end_pos": len(head) if end else None,
    }


@pytest.fixture
def make(tok, tmp_path):
    """Writes a run spec, and trace sets made from it."""
    spec = tmp_path / "spec"
    spec.mkdir()
    header = {
        "model": {"model_id": "test/tiny", "revision": "abc"},
        "benchmark": {"name": "bench"},
        "query_count": 2,
        "eos_ids": [tok.eos_token_id],
    }
    (spec / "runspec.json").write_text(json.dumps(header))
    (spec / "queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in QUERIES))
    common = {"model_id": "test/tiny", "model_revision": "abc", "benchmark": "bench"}
    manifest = new_manifest("runspec", **common, split="test", sources=[], libraries={})
    write_manifest(spec, manifest, files=["runspec.json", "queries.jsonl"])

    def traces(name, seed, texts, *, precision="bf16", finish="eos"):
        out = tmp_path / name
        out.mkdir()
        lines = [json.dumps(record(tok, q, seed, t, finish)) for q, t in enumerate(texts)]
        (out / "traces.jsonl").write_text("\n".join(lines) + "\n")
        m = new_manifest(
            "traces",
            inputs=[spec],
            **common,
            split="test",
            precision=precision,
            lm_head_dtype="bf16",
            checkpoint_sha256={},
            seeds=[seed],
            sampling={},
            device={},
        )
        write_manifest(out, m, files=["traces.jsonl"])
        return out

    return spec, traces


def test_splits_the_detokenized_output_at_think_end(tok):
    text = detokenize(tok, record(tok, 0, 7, RIGHT)["output_ids"], eos_ids=[tok.eos_token_id])
    assert text == RIGHT
    assert split_text(text, finished=True) == ("Let me see.\n", "\n\nSo \\boxed{4}.")


def test_a_cut_off_trace_has_no_final_text():
    assert split_text(CUT_OFF, finished=False) == (CUT_OFF, "")


def test_a_trace_that_ends_without_think_end_is_all_final_text():
    assert split_text("So \\boxed{4}.", finished=True)[1] == "So \\boxed{4}."


def test_grades_each_query_and_averages_seeds(tok, make):
    spec, traces = make
    dirs = [traces("s7", 7, [RIGHT, CHOICE]), traces("s8", 8, [OVERTHOUGHT, CHOICE])]
    grades = grade_traces(spec, dirs, tok)
    assert [(g["query_id"], g["seed"], g["correct"]) for g in grades] == [
        (0, 7, True),
        (1, 7, True),
        (0, 8, False),
        (1, 8, True),
    ]
    assert grades[2]["answer"] == "5"
    assert grades[2]["overthinking_stated"] and grades[2]["overthinking_mentioned"]
    s = summarize(grades)
    assert s["pass_at_1"] == 0.75
    assert s["pass_at_1_by_seed"] == {"7": 1.0, "8": 0.5}
    assert (s["errors"], s["overthinking_stated"]) == (1, 1)
    assert s["overthinking_stated_rate"] == 0.25
    assert s["overthinking_mentioned"] is None  # undefined for multiple choice
    math_only = summarize([g for g in grades if g["query_id"] == 0])
    assert (math_only["overthinking_mentioned"], math_only["overthinking_mentioned_rate"]) == (
        1,
        0.5,
    )


def test_a_correct_answer_that_is_never_committed_to_is_overthinking(tok, make):
    spec, traces = make
    d = traces("cut", 7, [CUT_OFF, CUT_OFF], finish="max_tokens")
    first = grade_traces(spec, [d], tok)[0]
    assert first["answer"] is None and not first["correct"]
    assert first["overthinking_stated"]


def test_a_run_of_closed_think_blocks_writes_only_final_text(tok, make):
    spec, traces = make
    header = json.loads((spec / "runspec.json").read_text())
    header["prompt_variant"] = {"name": "nothinking"}
    (spec / "runspec.json").write_text(json.dumps(header))
    manifest = read_manifest(spec, verify_files=False)
    write_manifest(spec, manifest, files=["runspec.json", "queries.jsonl"], replace=True)
    d = traces("nt", 7, [CUT_OFF, CUT_OFF], finish="max_tokens")
    first = grade_traces(spec, [d], tok)[0]
    assert (first["answer"], first["correct"]) == ("4", True)


def test_refuses_traces_that_do_not_belong_together(tok, make):
    spec, traces = make
    a = traces("a", 7, [RIGHT, CHOICE])
    with pytest.raises(ValueError, match="seed 7"):
        grade_traces(spec, [a, traces("again", 7, [RIGHT, CHOICE])], tok)
    with pytest.raises(ManifestError, match="precision"):
        grade_traces(spec, [a, traces("w3", 8, [RIGHT, CHOICE], precision="w3")], tok)
    with pytest.raises(ValueError, match="same queries"):
        grade_traces(spec, [a, traces("short", 9, [RIGHT])], tok)


def test_refuses_traces_of_another_run_spec(tok, make):
    spec, traces = make
    d = traces("a", 7, [RIGHT, CHOICE])
    path = spec / "manifest.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ManifestError, match="run spec"):
        grade_traces(spec, [d], tok)


def test_cli_writes_records_and_results(tok, make, tmp_path, monkeypatch):
    spec, traces = make
    d = traces("a", 7, [OVERTHOUGHT, CHOICE])
    monkeypatch.setattr("edgeexit.eval.__main__.load_tokenizer", lambda *_: tok)
    assert main(["--spec", str(spec), "--traces", str(d), "--out", str(tmp_path / "out")]) == 0
    (run,) = (tmp_path / "out").iterdir()
    records = [json.loads(line) for line in (run / "grades.jsonl").read_text().splitlines()]
    assert [(r["query_id"], r["seed"]) for r in records] == [(0, 7), (1, 7)]
    results = json.loads((run / "results.json").read_text())
    assert results["run_id"] == run.name
    assert results["precision"] == "bf16"
    assert results["summary"]["pass_at_1"] == 0.5
    assert results["traces"][0]["path"] == str(d)
