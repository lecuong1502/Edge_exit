"""The greedy check against tiny random HF models (docs/SPEC.md §6.9)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_generate import tiny_model  # noqa: E402

from edgeexit.manifest import new_manifest, write_manifest  # noqa: E402
from edgeexit.oracle.greedy import check_outputs, check_sequence, main  # noqa: E402

PROMPT = [1, 5, 9, 3]


def hf_greedy(model, prompt, n):
    ids = list(prompt)
    with torch.no_grad():
        for _ in range(n):
            ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
    return ids[len(prompt) :]


@pytest.fixture(scope="module")
def models():
    m16 = tiny_model().eval()
    return tiny_model().float().eval(), m16


def test_hf_greedy_output_has_no_mismatch(models):
    m32, m16 = models
    out = hf_greedy(m32, PROMPT, 20)
    r = check_sequence(m32, m16, PROMPT, out)
    assert r["tokens"] == 20
    assert r["mismatches"] == []
    assert r["first_divergence"] is None


def test_a_wrong_token_is_reported_with_its_margin_and_not_explained(models):
    m32, m16 = models
    out = hf_greedy(m32, PROMPT, 20)
    with torch.no_grad():
        z = m32(input_ids=torch.tensor([PROMPT + out[:7]])).logits[0, -1].double().numpy()
    wrong = int(z.argmin())
    r = check_sequence(m32, m16, PROMPT, [*out[:7], wrong])
    assert r["first_divergence"] == 7
    (m,) = r["mismatches"]
    assert (m["index"], m["token"], m["hf_token"]) == (7, wrong, out[7])
    assert m["margin"] == pytest.approx(z.max() - z.min(), rel=1e-5)
    assert not m["explained"]


def logits_after(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids])).logits[0, -1].double().numpy()


def find_position(models, explained):
    """A prompt whose runner-up token is (or is not) within the mean BF16 error of the best one."""
    m32, m16 = models
    rng = np.random.default_rng(0)
    for _ in range(3000):
        prompt = rng.integers(0, 128, 4).tolist()
        z32, z16 = logits_after(m32, prompt), logits_after(m16, prompt)
        runner_up, best = np.argsort(z32)[-2:].tolist()
        margin, tolerance = z32[best] - z32[runner_up], 2 * np.abs(z32 - z16).mean()
        # Stay away from the boundary, where a different FP32 kernel could change the answer.
        if (margin < 0.8 * tolerance) if explained else (margin > 1.2 * tolerance):
            return prompt, runner_up, margin, tolerance
    raise AssertionError("no such position")


@pytest.mark.parametrize("explained", [True, False])
def test_only_a_near_tie_within_the_bf16_error_is_explained(models, explained):
    prompt, runner_up, margin, tolerance = find_position(models, explained)
    r = check_sequence(*models, prompt, [runner_up])
    (m,) = r["mismatches"]
    assert m["margin"] == pytest.approx(margin, abs=1e-5)
    assert m["tolerance"] == pytest.approx(tolerance, rel=1e-2)
    assert m["explained"] is explained
    # How easily a wrong engine would pass: here, the runner-up passes at the only position or not.
    assert r["runner_up_explained"] == int(explained)


def write_spec(directory, prompts, eos_ids=(127,)):
    directory.mkdir()
    lines = [json.dumps({"query_id": i, "prompt_ids": p}) for i, p in prompts.items()]
    (directory / "queries.jsonl").write_text("\n".join(lines) + "\n")
    (directory / "runspec.json").write_text(json.dumps({"eos_ids": list(eos_ids)}))
    manifest = new_manifest(
        "runspec",
        model_id="test/tiny",
        model_revision="abc",
        benchmark="b",
        split="test",
        sources=[],
        libraries={},
    )
    write_manifest(directory, manifest, files=["queries.jsonl", "runspec.json"])


def test_outputs_file_is_matched_to_the_run_spec_by_query_id(models, tmp_path):
    m32, m16 = models
    prompts = {0: [1, 2], 4: PROMPT}
    write_spec(tmp_path / "spec", prompts)
    good = {"query_id": 4, "output_ids": hf_greedy(m32, PROMPT, 5), "finish_reason": "max_tokens"}
    outputs = tmp_path / "outputs.jsonl"
    outputs.write_text(json.dumps(good) + "\n")
    report = check_outputs(m32, m16, tmp_path / "spec", outputs)
    assert report["model_id"] == "test/tiny" and report["model_revision"] == "abc"
    assert [q["query_id"] for q in report["queries"]] == [4]
    summary = report["summary"]
    assert (summary["queries"], summary["identical_queries"], summary["tokens"]) == (1, 1, 5)
    assert (summary["mismatches"], summary["unexplained"]) == (0, 0)
    assert 0 <= summary["runner_up_explained"] <= 5
    assert summary["largest_margin"] is None

    outputs.write_text(json.dumps({**good, "query_id": 3}) + "\n")
    with pytest.raises(ValueError, match="query_id 3"):
        check_outputs(m32, m16, tmp_path / "spec", outputs)


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([], "no records"),
        ([([], "max_tokens")], "no output"),
        ([([1, 2, 3], "eos")], "does not end with an EOS"),
        ([([1, 7, 3], "max_tokens")], "goes on after an EOS"),
        ([([1, 7, 3, 7], "eos")], "goes on after an EOS"),
        ([([1, 2, 7], "max_tokens")], "finish_reason"),
        ([([1, 2, 3], "max_tokens"), ([1, 2], "max_tokens")], "token limit"),
        ([([1, 2, 3], "max_tokens"), ([1, 2, 3, 7], "eos")], "token limit"),
        ([([1, 2, 3], "stopped")], "finish_reason"),
    ],
)
def test_output_that_stops_in_the_wrong_place_is_refused(models, tmp_path, records, message):
    write_spec(tmp_path / "spec", {0: [1, 2], 1: PROMPT}, eos_ids=[7])
    outputs = tmp_path / "outputs.jsonl"
    lines = [
        json.dumps({"query_id": i, "output_ids": ids, "finish_reason": reason})
        for i, (ids, reason) in enumerate(records)
    ]
    outputs.write_text("".join(line + "\n" for line in lines))
    with pytest.raises(ValueError, match=message):
        check_outputs(*models, tmp_path / "spec", outputs)


def test_cli_refuses_to_overwrite_a_report(tmp_path):
    out = tmp_path / "report.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        main(["--spec", str(tmp_path), "--outputs", str(tmp_path / "o"), "--out", str(out)])
