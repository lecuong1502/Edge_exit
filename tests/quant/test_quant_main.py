"""The ``python -m edgeexit.quant`` CLI (issue #15)."""

import pytest

from edgeexit.manifest import ManifestError, new_manifest, write_manifest
from edgeexit.quant.__main__ import already_built, main, main_models, markdown_table
from edgeexit.runspec.config import ConfigError, load_model


def test_builds_the_main_matrix_by_default():
    assert main_models() == ["openreasoning-nemotron-1.5b", "qwen3-1.7b", "r1-distill-qwen-1.5b"]


def test_perplexity_refuses_a_missing_quantized_model_before_any_slow_step(tmp_path):
    with pytest.raises(FileNotFoundError, match="w4-gptq"):
        main(
            [
                "perplexity",
                "--model",
                "qwen3-1.7b",
                "--precision",
                "w4-gptq",
                "--root",
                str(tmp_path),
            ]
        )
    with pytest.raises(ConfigError, match="w2"):
        main(["perplexity", "--model", "qwen3-1.7b", "--precision", "w2", "--root", str(tmp_path)])
    assert not any(tmp_path.iterdir())


def test_markdown_table_names_the_run():
    results = {
        "run_id": "ppl-x",
        "seq_len": 2048,
        "sources": {"wikitext2": {}, "reasoning": {}},
        "rows": [
            {
                "model": "m",
                "precision": "w3",
                "wikitext2": {"perplexity": 10.12345},
                "reasoning": {"perplexity": 3.0},
            }
        ],
    }
    table = markdown_table(results)
    assert "| m | w3 | 10.123 | 3.000 |" in table and "Run `ppl-x`" in table


def test_a_rerun_skips_finished_builds_of_the_same_model_only(tmp_path):
    model = load_model("qwen3-1.7b")
    out = tmp_path / "w3"
    assert not already_built(out, model, "w3")
    out.mkdir()
    (out / "model.safetensors").write_bytes(b"x")
    fields = {
        "model_id": model.model_id,
        "model_revision": model.revision,
        "precision": "w3",
        "lm_head_dtype": "bf16",
        "checkpoint_sha256": {},
        "quantization": {},
        "calibration": None,
        "libraries": {},
    }
    write_manifest(out, new_manifest("quantized_model", **fields), files=["model.safetensors"])
    assert already_built(out, model, "w3")
    with pytest.raises(ManifestError, match="precision"):
        already_built(out, model, "w4-gptq")
