"""Run-spec builder, reader, and the T6 check, on a tokenizer trained in-process."""

import json

import pytest

pytest.importorskip("transformers")

from tiny_tokenizer import tiny_tokenizer  # noqa: E402

from edgeexit.manifest import ManifestError, read_manifest  # noqa: E402
from edgeexit.runspec.benchmarks import Query  # noqa: E402
from edgeexit.runspec.build import (  # noqa: E402
    build_runspec,
    check_runspec,
    read_runspec,
    write_runspec,
)
from edgeexit.runspec.config import (  # noqa: E402
    BenchmarkConfig,
    ModelConfig,
    Sampling,
    load_runspec_config,
)

MODEL = ModelConfig(
    name="tiny",
    model_id="test/tiny",
    revision="a" * 40,
    role="main",
    system_prompt="be brief",
    template_kwargs={"think": True},
    reasoning="test",
    sampling=Sampling(0.6, 0.95, 20, 32768),
)
BENCH = BenchmarkConfig(
    name="toy",
    repo="test/toy",
    revision="b" * 40,
    files=["toy.jsonl"],
    split="test",
    format="math500",
    prompt_template="{problem}\nPut the answer in \\boxed{{}}.",
)
QUERIES = [
    Query("q-a", BENCH.render(problem="What is 2 + 2?"), "4", {"level": 1}),
    Query("q-b", BENCH.render(problem="Wait, what is 12?"), "12"),
]


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer(think_special=True)


@pytest.fixture(scope="module")
def spec(tok):
    return build_runspec(tok, MODEL, BENCH, load_runspec_config(), QUERIES, eos_ids=[0])


def test_records_carry_index_ids_prompt_ids_and_gold(spec, tok):
    assert [r["query_id"] for r in spec.queries] == [0, 1]
    assert [r["source_id"] for r in spec.queries] == ["q-a", "q-b"]
    assert spec.queries[0]["gold_answer"] == "4"
    assert spec.queries[0]["meta"] == {"level": 1}
    text = tok.decode(spec.queries[0]["prompt_ids"])
    assert text.startswith("<|system|>be brief<|end|><|user|>What is 2 + 2?")
    assert text.endswith("<|assistant|><think>\n")


def test_header_holds_every_global_field_of_spec_6_2(spec, tok):
    h = spec.header
    assert h["query_count"] == 2
    assert h["eos_ids"] == [0]
    assert h["think_end_ids"] == [[tok.convert_tokens_to_ids("</think>")]]
    assert h["step_boundary_ids"] and all("\n\n" in tok.decode([i]) for i in h["step_boundary_ids"])
    assert set(h["cue_ids"]) == {c.name for c in load_runspec_config().cues}
    assert h["cue_sets"]["deer"] == ["Wait"]
    names = [p["name"] for p in h["probe_prompts"]]
    assert names == [p.name for p in load_runspec_config().probe_prompts]
    for entry in h["probe_prompts"] + h["exit_suffixes"]:
        assert entry["ids"] == tok(entry["text"], add_special_tokens=False)["input_ids"]
    # The variant field of a side-branch ID is the index in its list (ADR-0009).
    for key in ("probe_prompts", "exit_suffixes"):
        assert [e["variant"] for e in h[key]] == list(range(len(h[key])))
    assert h["answer_delimiters"][0]["name"] == "boxed_open"
    assert h["sampling"]["main"] == MODEL.sampling.as_dict()
    assert h["sampling"]["probe"]["temperature"] == 0.6
    assert h["branch_kind_codes"] == {
        "trial_answer": 1,
        "probe": 2,
        "exit_answer": 3,
        "label_answer": 4,
    }
    assert h["model"]["revision"] == "a" * 40
    assert len(h["model"]["chat_template_sha256"]) == 64
    assert h["vocab_size"] == len(tok)


def test_write_read_round_trip_with_manifest(spec, tmp_path):
    out = tmp_path / "rs"
    write_runspec(out, spec, sources=[{"name": "toy", "repo": "test/toy"}])
    m = read_manifest(out, kind="runspec")
    assert set(m["files"]) == {"runspec.json", "queries.jsonl"}
    assert (m["model_id"], m["benchmark"], m["split"]) == ("test/tiny", "toy", "test")
    assert {"transformers", "tokenizers"} <= set(m["libraries"])
    back = read_runspec(out, expect={"model_revision": "a" * 40})
    assert back.header == json.loads(json.dumps(spec.header))
    assert back.queries == json.loads(json.dumps(spec.queries))
    with pytest.raises(ManifestError, match="model_revision"):
        read_runspec(out, expect={"model_revision": "c" * 40})


def test_writing_is_deterministic(spec, tmp_path):
    for d in ("a", "b"):
        write_runspec(tmp_path / d, spec, sources=[])
    for name in ("runspec.json", "queries.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_writer_refuses_an_existing_run_spec_unless_replacing(spec, tmp_path):
    write_runspec(tmp_path, spec, sources=[])
    with pytest.raises(ManifestError, match="exists"):
        write_runspec(tmp_path, spec, sources=[])
    write_runspec(tmp_path, spec, sources=[], replace=True)


def test_t6_passes_on_a_faithful_run_spec(spec, tok, tmp_path):
    write_runspec(tmp_path, spec, sources=[])
    assert check_runspec(read_runspec(tmp_path), tok, MODEL, QUERIES, load_runspec_config()) == []


def test_t6_reports_a_changed_prompt_id(spec, tok, tmp_path):
    write_runspec(tmp_path, spec, sources=[])
    lines = (tmp_path / "queries.jsonl").read_text().splitlines()
    rec = json.loads(lines[1])
    rec["prompt_ids"][-2] += 1
    lines[1] = json.dumps(rec)
    (tmp_path / "queries.jsonl").write_text("\n".join(lines) + "\n")
    # The manifest catches the edit first ...
    with pytest.raises(ManifestError, match="sha256"):
        read_runspec(tmp_path)
    # ... and T6 catches it in the content itself.
    bad = read_runspec(tmp_path, verify_files=False)
    problems = check_runspec(bad, tok, MODEL, QUERIES, load_runspec_config())
    assert len(problems) == 1 and "query 1" in problems[0]


def test_t6_reports_a_double_bos_style_mismatch(spec, tok):
    from dataclasses import replace

    wrong_model = replace(MODEL, system_prompt=None)  # renders a different prompt
    problems = check_runspec(spec, tok, wrong_model, QUERIES, load_runspec_config())
    assert len(problems) == 2


def test_t6_reports_a_changed_inserted_string(spec, tok):
    import copy

    edited = copy.deepcopy(spec)
    edited.header["exit_suffixes"][0]["ids"] = [1, 2, 3]
    problems = check_runspec(edited, tok, MODEL, QUERIES, load_runspec_config())
    assert any("exit_suffixes" in p for p in problems)
