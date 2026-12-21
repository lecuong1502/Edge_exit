"""Golden-file reference models for quantized models (docs/SPEC.md §6.8, issue #15)."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("llmcompressor")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from test_quant_build import build, tiny_model_dir  # noqa: E402

from edgeexit.oracle.__main__ import main as oracle_main  # noqa: E402
from edgeexit.oracle.generate import generate_golden  # noqa: E402
from edgeexit.oracle.quantized import (  # noqa: E402
    fp8_input,
    fp8_input_fixture,
    reference_models,
    unpack_rows,
)


@pytest.fixture(scope="module")
def quantized(tmp_path_factory):
    root = tmp_path_factory.mktemp("quantized")
    src = tiny_model_dir(root / "bf16")
    for code in ("w4-awq", "w4-gptq", "w3", "fp8"):
        build(src, root / code, code)
    return root


@pytest.mark.parametrize("bits", [3, 4])
def test_unpacking_follows_the_bit_stream_layout_of_compressed_tensors(bits):
    from compressed_tensors.compressors import pack_to_int32

    g = torch.Generator().manual_seed(bits)
    lo = -(1 << (bits - 1))
    q = torch.randint(lo, -lo, (6, 70), generator=g, dtype=torch.int8)
    packed = pack_to_int32(q, bits).numpy()
    assert np.array_equal(unpack_rows(packed, bits, 70), q.numpy())


@pytest.mark.parametrize("code", ["w4-awq", "w4-gptq", "w3", "fp8"])
def test_the_reference_holds_the_weights_transformers_decompresses(quantized, code):
    m16, m32, info = reference_models(quantized / code)
    hf = transformers.AutoModelForCausalLM.from_pretrained(quantized / code, dtype=torch.bfloat16)
    ids = torch.randint(0, 512, (1, 12), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ours, theirs, ref = m16(ids).logits, hf(ids).logits, m32(ids).logits  # hf decompresses
    for name in ("model.layers.0.self_attn.q_proj.weight", "model.layers.1.mlp.down_proj.weight"):
        exact = m32.get_parameter(name)
        assert exact.dtype == torch.float32
        assert torch.equal(exact.to(torch.bfloat16), hf.get_parameter(name).detach())
        assert torch.equal(m16.get_parameter(name), exact.to(torch.bfloat16))
    assert torch.equal(m32.lm_head.weight, hf.lm_head.weight.float())  # the LM head stays BF16
    assert torch.equal(ours, theirs) or (ours.float() - theirs.float()).abs().max() < 0.1
    assert (ref - theirs.float()).abs().max() < 0.25
    assert (info["input_quantization"] is not None) == (code == "fp8")


def test_fp8_input_scales_each_row_in_bf16_to_the_e4m3_range():
    x = torch.tensor([[448.0, 1.0, -2.0], [0.0, 0.0, 0.0], [1.0, 0.3, 0.0]])
    y = fp8_input(x)
    assert y.dtype == torch.float32
    assert torch.equal(y[0], x[0])  # s = 1: these are E4M3 values already
    assert torch.equal(y[1], x[1])  # a zero row stays zero
    s = torch.tensor(1.0, dtype=torch.bfloat16) / 448  # rounded to BF16
    q = (torch.tensor(0.3).to(torch.bfloat16) / s).to(torch.float8_e4m3fn).to(torch.bfloat16)
    assert y[2, 1] == (q * s).float()


def test_the_committed_fp8_input_fixture_is_what_the_oracle_writes():
    path = Path(__file__).parents[2] / "nanoinfer/tests/data/fp8_input.json"
    assert path.read_text() == fp8_input_fixture()


def test_fp8_input_is_what_compressed_tensors_applies(quantized):
    hf = transformers.AutoModelForCausalLM.from_pretrained(quantized / "fp8", dtype=torch.bfloat16)
    with torch.no_grad():
        hf(torch.tensor([[1, 2]]))  # decompresses the weights
        layer = hf.model.layers[0].mlp.down_proj
        x = (torch.randn(32, 256, generator=torch.Generator().manual_seed(0)) * 4).to(
            torch.bfloat16
        )
        x[3] = 0
        quantized_input = layer(x)
        scheme = layer.quantization_scheme
        scheme.input_activations, keep = None, scheme.input_activations
        ours = layer(fp8_input(x))
        scheme.input_activations = keep
    assert torch.equal(quantized_input, ours)


def test_golden_files_of_a_quantized_model_keep_its_exact_weights(quantized, tmp_path):
    m16, m32, info = reference_models(quantized / "w4-gptq")
    index = generate_golden(
        m16,
        {"p": [1, 2, 3, 4]},
        tmp_path / "golden",
        provenance={"model_id": "test/tiny", "model_revision": "a" * 40},
        threads=2,
        reference=m32,
        weights_dtype=info["weights"],
    )
    params = {t["param_name"]: t for c in index["cases"] for t in c["tensors"] if "param_name" in t}
    assert params["model.layers.0.self_attn.q_proj.weight"]["dtype"] == "f32"
    assert params["model.embed_tokens.weight"]["dtype"] == "bf16"
    assert params["lm_head.weight"]["dtype"] == "bf16"
    on_disk = json.loads((tmp_path / "golden" / "index.json").read_text())
    assert on_disk["reference"]["weights_dtype"].startswith("dequantized")


def test_the_oracle_cli_writes_golden_files_for_a_quantized_model(quantized, tmp_path, monkeypatch):
    import edgeexit.oracle.__main__ as cli

    # The toy tokenizer knows none of the prompts' words; the prompts' ids are not under test.
    monkeypatch.setattr(cli, "tokenize_prompts", lambda _tok: {p: [1, 2, 3] for p in cli.PROMPTS})
    out = tmp_path / "golden"
    oracle_main(["--quantized", str(quantized / "fp8"), "--out", str(out), "--threads", "2"])
    index = json.loads((out / "index.json").read_text())
    assert index["precision"] == "fp8" and index["model_id"] == "test/tiny"
    assert index["quantization"]["input_quantization"].startswith("dynamic per-token FP8")
    cases = {c["name"]: c for c in index["cases"]}
    assert set(cases) >= {"q_proj", "mlp", "model/plain"}
    assert cases["q_proj"]["attrs"]["input_quantization"].startswith("dynamic per-token FP8")
    assert "input_quantization" not in cases["rmsnorm"]["attrs"]
    with pytest.raises(SystemExit, match="manifest"):
        oracle_main(["--quantized", str(quantized / "fp8"), "--revision", "main"])
