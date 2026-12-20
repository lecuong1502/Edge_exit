"""Golden-file reference models for quantized checkpoints (docs/SPEC.md §6.8, issue #15)."""

import json

import numpy as np
import pytest

pytest.importorskip("llmcompressor")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from test_quant_build import build, tiny_model_dir  # noqa: E402

from edgeexit.oracle.__main__ import main as oracle_main  # noqa: E402
from edgeexit.oracle.generate import generate_golden  # noqa: E402
from edgeexit.oracle.quantized import fp8_input, reference_models, unpack_rows  # noqa: E402


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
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
def test_the_reference_holds_the_weights_transformers_decompresses(checkpoints, code):
    m16, m32, info = reference_models(checkpoints / code)
    hf = transformers.AutoModelForCausalLM.from_pretrained(checkpoints / code, dtype=torch.bfloat16)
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


def test_fp8_input_scales_each_row_to_the_e4m3_range():
    x = torch.tensor([[448.0, 1.0, -2.0], [0.0, 0.0, 0.0], [1.0, 0.3, 0.0]])
    y = fp8_input(x)
    assert torch.equal(y[0], x[0])  # s = 1: these are E4M3 values already
    assert torch.equal(y[1], x[1])  # a zero row stays zero
    s = 1.0 / 448.0
    assert y[2, 1] == (torch.tensor(0.3 / s).to(torch.float8_e4m3fn).float() * s)


def test_golden_files_of_a_quantized_checkpoint_keep_its_exact_weights(checkpoints, tmp_path):
    m16, m32, info = reference_models(checkpoints / "w4-gptq")
    index = generate_golden(
        m16,
        {"p": [1, 2, 3, 4]},
        tmp_path / "golden",
        provenance={"model_id": "test/tiny", "model_revision": "a" * 40},
        threads=2,
        reference=m32,
        weights=info["weights"],
    )
    params = {t["param_name"]: t for c in index["cases"] for t in c["tensors"] if "param_name" in t}
    assert params["model.layers.0.self_attn.q_proj.weight"]["dtype"] == "f32"
    assert params["model.embed_tokens.weight"]["dtype"] == "bf16"
    assert params["lm_head.weight"]["dtype"] == "bf16"
    on_disk = json.loads((tmp_path / "golden" / "index.json").read_text())
    assert on_disk["reference"]["weights_dtype"].startswith("dequantized")


def test_the_oracle_cli_writes_golden_files_for_a_checkpoint(checkpoints, tmp_path, monkeypatch):
    import edgeexit.oracle.__main__ as cli

    # The toy tokenizer knows none of the prompts' words; the prompts' ids are not under test.
    monkeypatch.setattr(cli, "tokenize_prompts", lambda _tok: {p: [1, 2, 3] for p in cli.PROMPTS})
    out = tmp_path / "golden"
    oracle_main(["--checkpoint", str(checkpoints / "fp8"), "--out", str(out), "--threads", "2"])
    index = json.loads((out / "index.json").read_text())
    assert index["precision"] == "fp8" and index["model_id"] == "test/tiny"
    assert index["quantization"]["input_quantization"].startswith("dynamic per-token FP8")
    assert {c["name"] for c in index["cases"]} >= {"q_proj", "mlp", "model/plain"}
    with pytest.raises(SystemExit, match="manifest"):
        oracle_main(["--checkpoint", str(checkpoints / "fp8"), "--revision", "main"])
