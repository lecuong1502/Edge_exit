"""Correctness labels: grading exit answers, each joined to its (query, position, exit suffix)."""

import json

import pytest

pytest.importorskip("transformers")

from tiny_tokenizer import tiny_tokenizer  # noqa: E402

from edgeexit.eval.labels import grade_answers, main, summarize  # noqa: E402
from edgeexit.manifest import ManifestError, new_manifest, write_manifest  # noqa: E402

QUERIES = [
    {"query_id": 0, "source_id": "a", "prompt_ids": [1], "gold_answer": "4", "meta": {}},
    {
        "query_id": 1,
        "source_id": "b",
        "prompt_ids": [1],
        "gold_answer": "B",
        "meta": {"choices": {"A": "red", "B": "blue"}},
    },
]
# The first leaves the answer to the model; the second opens the box itself.
SUFFIXES = ["\n</think>\n\n", "</think> Final Answer: \\boxed{"]


@pytest.fixture(scope="module", params=[True, False], ids=["special", "plain"])
def tok(request):
    return tiny_tokenizer(think_special=request.param)


@pytest.fixture
def make(tok, tmp_path):
    """Writes a run spec, and answers directories made from it."""

    def ids(text):
        return tok.encode(text, add_special_tokens=False)

    spec = tmp_path / "spec"
    spec.mkdir()
    header = {
        "model": {"model_id": "test/tiny", "revision": "abc"},
        "benchmark": {"name": "bench"},
        "query_count": 2,
        "eos_ids": [tok.eos_token_id],
        "exit_suffixes": [{"variant": i, "ids": ids(s)} for i, s in enumerate(SUFFIXES)],
    }
    (spec / "runspec.json").write_text(json.dumps(header))
    (spec / "queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in QUERIES))
    common = {"model_id": "test/tiny", "model_revision": "abc", "benchmark": "bench"}
    manifest = new_manifest("runspec", **common, split="test", sources=[], libraries={})
    write_manifest(spec, manifest, files=["runspec.json", "queries.jsonl"])

    def answers(name, records):
        out = tmp_path / name
        out.mkdir()
        lines = []
        for query_id, position, suffix, text, finish in records:
            eos = [tok.eos_token_id] if finish == "eos" else []
            record = {
                "query_id": query_id,
                "seed": 7,
                "position": position,
                "exit_suffix_id": suffix,
                "output_ids": ids(text) + eos,
                "finish_reason": finish,
            }
            lines.append(json.dumps(record) + "\n")
        (out / "answers.jsonl").write_text("".join(lines))
        m = new_manifest(
            "answers",
            inputs=[spec],
            **common,
            split="test",
            precision="bf16",
            lm_head_dtype="bf16",
            checkpoint_sha256={},
            seeds=[7],
            sampling={"max_new_tokens": 512},
            device={},
        )
        write_manifest(out, m, files=["answers.jsonl"])
        return out

    return spec, answers


ANSWERS = [
    (0, 10, 0, "So \\boxed{4}.", "eos"),
    (0, 10, 1, "4}", "eos"),  # The suffix opened the box.
    (0, 30, 0, "So \\boxed{5}.", "eos"),
    (0, 50, 1, "4", "max_tokens"),  # The box never closes.
    (1, 0, 1, "B}", "eos"),
]


def test_labels_each_exit_answer_with_its_suffix_in_front(tok, make):
    spec, answers = make
    labels = grade_answers(spec, answers("a", ANSWERS), tok)
    assert [(x["query_id"], x["position"], x["exit_suffix_id"], x["correct"]) for x in labels] == [
        (0, 10, 0, True),
        (0, 10, 1, True),
        (0, 30, 0, False),
        (0, 50, 1, False),
        (1, 0, 1, True),
    ]
    assert [x["answer"] for x in labels] == ["4", "4", "5", None, "B"]
    assert labels[0]["seed"] == 7
    s = summarize(labels)
    assert s["exit_suffix_ids"] == [0, 1]
    assert (s["labels"], s["correct"], s["no_answer"], s["max_tokens"]) == (5, 3, 1, 1)


def test_refuses_answers_of_another_run_spec(tok, make):
    spec, answers = make
    d = answers("a", ANSWERS)
    path = spec / "manifest.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ManifestError, match="run spec"):
        grade_answers(spec, d, tok)


def test_cli_writes_labels_and_results(tok, make, tmp_path, monkeypatch):
    spec, answers = make
    d = answers("a", ANSWERS)
    monkeypatch.setattr("edgeexit.eval.labels.load_tokenizer", lambda *_: tok)
    assert main(["--spec", str(spec), "--answers", str(d), "--out", str(tmp_path / "out")]) == 0
    (run,) = (tmp_path / "out").iterdir()
    assert run.name.startswith("labels-")
    assert len((run / "labels.jsonl").read_text().splitlines()) == 5
    results = json.loads((run / "results.json").read_text())
    assert results["summary"]["correct"] == 3
    assert results["answers"]["path"] == str(d)
    assert results["labels_sha256"]
