"""Run-spec builder, reader, and the T6 check, on a tokenizer trained in-process."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("transformers")

from tiny_tokenizer import tiny_tokenizer  # noqa: E402

from edgeexit.manifest import ManifestError, read_manifest  # noqa: E402
from edgeexit.runspec.benchmarks import Query  # noqa: E402
from edgeexit.runspec.build import (  # noqa: E402
    RunSpecInputs,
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
    benchmarks=["toy"],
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
def inputs():
    tok = tiny_tokenizer(think_special=True)
    return RunSpecInputs(tok, MODEL, BENCH, load_runspec_config(), QUERIES, eos_ids=[0])


@pytest.fixture(scope="module")
def tok(inputs):
    return inputs.tok


@pytest.fixture(scope="module")
def spec(inputs):
    return build_runspec(inputs)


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


def test_t6_passes_on_a_faithful_run_spec(spec, inputs, tmp_path):
    write_runspec(tmp_path, spec, sources=inputs.sources())
    assert check_runspec(read_runspec(tmp_path), inputs) == []


def edit_query(directory, index, change):
    lines = (directory / "queries.jsonl").read_text().splitlines()
    record = json.loads(lines[index])
    change(record)
    lines[index] = json.dumps(record)
    (directory / "queries.jsonl").write_text("\n".join(lines) + "\n")


def test_t6_reports_a_changed_prompt_id(spec, inputs, tmp_path):
    write_runspec(tmp_path, spec, sources=[])
    edit_query(tmp_path, 1, lambda r: r["prompt_ids"].__setitem__(-2, r["prompt_ids"][-2] + 1))
    # The manifest catches the edit first ...
    with pytest.raises(ManifestError, match="sha256"):
        read_runspec(tmp_path)
    # ... and T6 catches it in the content itself, from both directions.
    problems = check_runspec(read_runspec(tmp_path, verify_files=False), inputs)
    assert any("query 1" in p and "HF" in p for p in problems)
    assert any("query 1" in p and "decode" in p for p in problems)


def test_t6_reports_a_prompt_rendered_with_other_settings(spec, inputs):
    from dataclasses import replace

    other = replace(inputs, model=replace(MODEL, system_prompt=None))
    problems = check_runspec(spec, other)
    assert sum("prompt_ids differ from HF" in p for p in problems) == 2
    assert "runspec.json model differs from a fresh build" in problems


@pytest.mark.parametrize(
    "field",
    ["think_end_ids", "step_boundary_ids", "cue_ids", "exit_suffixes", "eos_ids", "vocab_size"],
)
def test_t6_reports_any_changed_global_id_field(spec, inputs, field):
    import copy

    edited = copy.deepcopy(spec)
    value = edited.header[field]
    if field == "cue_ids":
        value["wait"] = [[1, 2, 3]]
    elif field == "exit_suffixes":
        value[0]["ids"] = [1, 2, 3]
    elif field == "vocab_size":
        edited.header[field] = value + 1
    else:
        value.append([9, 9] if field == "think_end_ids" else 9)
    problems = check_runspec(edited, inputs)
    assert any(field in p for p in problems), problems


def test_brace_tokens_find_the_end_of_a_boxed_answer(spec, tok):
    braces = {i: (low, net) for i, low, net, _ in spec.header["brace_tokens"]}
    ids = tok("\\frac{1}{2}} is it", add_special_tokens=False)["input_ids"]
    depth, end = 0, None
    for n, i in enumerate(ids):
        low, net = braces.get(i, (0, 0))
        if depth + low < 0:
            end = n
            break
        depth += net
    assert tok.decode(ids[: end + 1]).startswith("\\frac{1}{2}}")
    assert not tok.decode(ids[:end]).startswith("\\frac{1}{2}}")


@pytest.mark.parametrize("opened", [True, False], ids=["template opens <think>", "model opens it"])
def test_nothinking_closes_an_empty_think_block_in_the_prompt(inputs, spec, opened):
    variant = load_runspec_config().prompt_variants["nothinking"]
    model = replace(MODEL, template_kwargs={"think": opened})
    changed = replace(inputs, model=model, variant=variant)
    nothinking = build_runspec(changed)
    text = inputs.tok.decode(nothinking.queries[0]["prompt_ids"])
    assert text.endswith(
        "<|assistant|><think>\nOkay, I think I have finished thinking.\n</think>\n\n"
    )
    assert text.count("<think>") == 1
    assert nothinking.header["prompt_variant"]["name"] == "nothinking"
    assert check_runspec(nothinking, changed) == []
    # An ordinary run spec does not name a variant, and is not taken for one.
    assert "prompt_variant" not in spec.header
    assert any("prompt_variant" in p for p in check_runspec(nothinking, inputs))


def test_stop_strings_hold_for_the_models_own_tokens(spec, tok):
    stop = spec.header["stop_strings"][0]
    assert stop["name"] == "deer.trial_answer"
    assert "case_sensitive" not in stop
    rows = {row[0]: row[1:] for row in stop["tokens"]}
    ids = tok("{4}.\n\nWait", add_special_tokens=False)["input_ids"]
    state, n = 0, 0
    while state >= 0:
        state = rows.get(ids[n], [0] * stop["states"])[state]
        n += 1
    assert "}." in tok.decode(ids[:n]) and "}." not in tok.decode(ids[: n - 1])
    # Special tokens are left out of the text that is searched, and </think> is one here.
    (think_end,) = tok("</think>", add_special_tokens=False)["input_ids"]
    assert rows[think_end] == list(range(stop["states"]))


def test_hesitation_words_are_found_anywhere_in_the_text_and_in_any_case(spec, tok):
    stop = spec.header["stop_strings"][1]
    assert stop["name"] == "dynasor.hesitation"
    assert stop["case_sensitive"] is False
    rows = {row[0]: row[1:] for row in stop["tokens"]}

    def found(ids):
        state = 0
        for i in ids:
            state = rows.get(i, [0] * stop["states"])[state]
            if state < 0:
                return True
        return False

    def split(*parts):
        return [i for p in parts for i in tok(p, add_special_tokens=False)["input_ids"]]

    texts = [
        "4}\n\\]\n\nWait",
        "4} HOLD on",
        "4}. Now",
        "4} is known",
        "4} Hmm",
        "4}\n\\]",
        "W ait",
    ]
    for text in texts:
        want = any(w in text.lower() for w in ("wait", "hold", "but", "okay", "no", "hmm"))
        assert found(split(text)) == want, text
        assert found(split(*text)) == want, text  # One character at a time.


def test_t6_passes_on_a_run_spec_from_before_a_stop_string_was_added(spec, inputs):
    stops = spec.header["stop_strings"]
    old = replace(spec, header={**spec.header, "stop_strings": stops[:1]})
    assert check_runspec(old, inputs) == []
    wrong = replace(spec, header={**spec.header, "stop_strings": [{**stops[0], "states": 1}]})
    assert any("stop_strings" in p for p in check_runspec(wrong, inputs))


@pytest.mark.parametrize("field", ["brace_tokens", "stop_strings"])
def test_t6_passes_on_a_run_spec_from_before_a_field_was_added(spec, inputs, field):
    old = replace(spec, header={k: v for k, v in spec.header.items() if k != field})
    assert check_runspec(old, inputs) == []
    wrong = replace(spec, header={**spec.header, field: []})
    assert any(field in p for p in check_runspec(wrong, inputs))
