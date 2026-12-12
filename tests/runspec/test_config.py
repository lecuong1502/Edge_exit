"""Run-spec configs under configs/ load and validate (no network, runs on CI)."""

import re

import pytest

from edgeexit.runspec.config import (
    CONFIG_DIR,
    ConfigError,
    Sampling,
    load_benchmarks,
    load_model,
    load_runspec_config,
    model_names,
)

ALL_MODELS = [
    "nemotron-nano-4b",
    "openreasoning-nemotron-1.5b",
    "qwen3-1.7b",
    "r1-distill-qwen-1.5b",
]


def test_every_model_of_adr_0007_has_a_config():
    assert model_names() == ALL_MODELS


@pytest.mark.parametrize("name", ALL_MODELS)
def test_model_configs_are_pinned_and_complete(name):
    m = load_model(name)
    assert m.name == name
    assert re.fullmatch(r"[0-9a-f]{40}", m.revision)
    assert m.role in ("main", "extension")
    assert m.sampling.max_new_tokens == 32768
    assert 0 < m.sampling.temperature <= 1 and 0 < m.sampling.top_p <= 1


def test_model_specific_settings_from_the_cards():
    assert load_model("r1-distill-qwen-1.5b").system_prompt is None
    assert load_model("qwen3-1.7b").template_kwargs == {"enable_thinking": True}
    assert load_model("qwen3-1.7b").sampling.top_k == 20
    assert load_model("nemotron-nano-4b").system_prompt == "detailed thinking on"
    assert load_model("nemotron-nano-4b").role == "extension"


def test_messages_put_the_system_prompt_first_when_there_is_one():
    assert load_model("r1-distill-qwen-1.5b").messages("Q") == [{"role": "user", "content": "Q"}]
    assert load_model("nemotron-nano-4b").messages("Q") == [
        {"role": "system", "content": "detailed thinking on"},
        {"role": "user", "content": "Q"},
    ]


def test_unknown_model_names_the_known_ones():
    with pytest.raises(ConfigError, match="r1-distill-qwen-1.5b"):
        load_model("gpt-2")


def test_benchmarks_are_pinned_and_render_their_prompt():
    benchmarks = load_benchmarks()
    assert list(benchmarks) == ["math500", "gsm8k", "aime2025", "gpqa_diamond"]
    for b in benchmarks.values():
        assert re.fullmatch(r"[0-9a-f]{40}", b.revision)
        assert b.files
    math = benchmarks["math500"].render(problem="What is 1+1?")
    assert math == (
        "What is 1+1?\nPlease reason step by step, and put your final answer within \\boxed{}."
    )
    gpqa = benchmarks["gpqa_diamond"].render(question="Q?", A="a", B="b", C="c", D="d")
    assert gpqa.startswith("What is the correct answer to this question: Q?\nChoices:\nA. a\n")
    assert gpqa.endswith("into a \\boxed{}")
    assert benchmarks["gpqa_diamond"].choice_seed == 0


def test_runspec_strings_and_branch_kinds():
    c = load_runspec_config()
    assert c.think_end == "</think>"
    assert c.step_boundary == "\n\n"
    assert [p.name for p in c.probe_prompts][:1] == ["deer.inducer"]
    assert "dynasor" in [s.name for s in c.exit_suffixes]
    assert c.probe_prompts[2].text.endswith("\\[ \\boxed{")
    assert {k: v.code for k, v in c.branch_kinds.items()} == {
        "trial_answer": 1,
        "probe": 2,
        "exit_answer": 3,
        "label_answer": 4,
    }
    assert c.branch_kinds["probe"].sampling == Sampling(0.6, 0.95, 0, 20)
    assert c.cue_sets["lynx"] == ["hmm", "wait", "alternatively"]


def test_cue_sets_must_name_defined_cues(tmp_path):
    bad = tmp_path / "runspec.yaml"
    text = (CONFIG_DIR / "runspec.yaml").read_text()
    bad.write_text(text.replace("deer: [Wait]", "deer: [Wiat]"))
    with pytest.raises(ConfigError, match="Wiat"):
        load_runspec_config(bad)


def test_sampling_is_validated():
    with pytest.raises(ConfigError, match="top_p"):
        Sampling(temperature=0.6, top_p=1.5, top_k=0, max_new_tokens=10)
    with pytest.raises(ConfigError, match="max_new_tokens"):
        Sampling(temperature=0.6, top_p=0.9, top_k=0, max_new_tokens=0)


def test_benchmarks_per_model_follow_adr_0007():
    from edgeexit.runspec.config import run_matrix

    every = ["math500", "gsm8k", "aime2025", "gpqa_diamond"]
    for name in ["r1-distill-qwen-1.5b", "qwen3-1.7b", "openreasoning-nemotron-1.5b"]:
        assert load_model(name).benchmarks == every
    # ADR-0007: the extension subset runs on MATH-500 and GPQA-Diamond only.
    assert load_model("nemotron-nano-4b").benchmarks == ["math500", "gpqa_diamond"]
    pairs = run_matrix()
    assert ("nemotron-nano-4b", "gsm8k") not in pairs
    assert ("r1-distill-qwen-1.5b", "math500") in pairs
    assert len(pairs) == 3 * 4 + 2


def test_model_benchmarks_must_exist(tmp_path):
    from edgeexit.runspec.config import run_matrix

    models = tmp_path / "models"
    models.mkdir()
    text = (CONFIG_DIR / "models" / "qwen3-1.7b.yaml").read_text()
    (models / "qwen3-1.7b.yaml").write_text(text.replace("aime2025", "aime2024"))
    (tmp_path / "benchmarks.yaml").write_text((CONFIG_DIR / "benchmarks.yaml").read_text())
    with pytest.raises(ConfigError, match="aime2024"):
        run_matrix(tmp_path)


def test_inserted_strings_fit_the_8_bit_variant_field(tmp_path):
    text = (CONFIG_DIR / "runspec.yaml").read_text()
    extra = "".join(f"  - {{name: x{k}, text: x{k}}}\n" for k in range(257))
    bad = tmp_path / "runspec.yaml"
    bad.write_text(text.replace("exit_suffixes:\n", "exit_suffixes:\n" + extra, 1))
    with pytest.raises(ConfigError, match="256"):
        load_runspec_config(bad)
