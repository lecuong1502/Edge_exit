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


def test_a_near_tie_that_bf16_could_flip_is_explained(models):
    m32, m16 = models
    out = hf_greedy(m32, PROMPT, 8)
    with torch.no_grad():
        ids = torch.tensor([PROMPT + out[:7]])
        z32 = m32(input_ids=ids).logits[0, -1].double().numpy()
        z16 = m16(input_ids=ids).logits[0, -1].double().numpy()
    tolerance = 2 * np.abs(z32 - z16).max()
    runner_up = int(np.argsort(z32)[-2])
    (m,) = check_sequence(m32, m16, PROMPT, [*out[:7], runner_up])["mismatches"]
    assert m["tolerance"] == pytest.approx(tolerance, rel=1e-3)
    assert m["explained"] == (z32.max() - z32[runner_up] <= tolerance)


def write_spec(directory, prompts):
    directory.mkdir()
    lines = [json.dumps({"query_id": i, "prompt_ids": p}) for i, p in prompts.items()]
    (directory / "queries.jsonl").write_text("\n".join(lines) + "\n")
    (directory / "runspec.json").write_text("{}")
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
    assert report["summary"] == {
        "queries": 1,
        "identical_queries": 1,
        "tokens": 5,
        "mismatches": 0,
        "unexplained": 0,
    }

    outputs.write_text(json.dumps({**good, "query_id": 3}) + "\n")
    with pytest.raises(ValueError, match="query_id 3"):
        check_outputs(m32, m16, tmp_path / "spec", outputs)


def test_cli_refuses_to_overwrite_a_report(tmp_path):
    out = tmp_path / "report.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        main(["--spec", str(tmp_path), "--outputs", str(tmp_path / "o"), "--out", str(out)])
