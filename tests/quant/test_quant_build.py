"""Quantized models built with llm-compressor (docs/SPEC.md §4.2, issue #15)."""

import json

import pytest

pytest.importorskip("llmcompressor")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from edgeexit.manifest import read_manifest  # noqa: E402
from edgeexit.quant.build import build_quantized_model, lm_head_dtype, safetensors_header  # noqa: E402
from edgeexit.quant.config import load_quant_config  # noqa: E402

VOCAB = 512


def tiny_model_dir(path, *, tied=False):
    """A random Qwen2 model whose Linear inputs (128, 256) split into groups of 128."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    config = transformers.Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=tied,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(path)
    tk = Tokenizer(models.WordLevel({f"t{i}": i for i in range(VOCAB)}, unk_token="t0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="t0", pad_token="t0"
    )
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}t1"
    tokenizer.save_pretrained(path)
    return path


CALIBRATION = {"repo": "org/text", "revision": "f" * 40, "file": "x", "samples": 4, "seq_len": 32}


def calibration_ids():
    g = torch.Generator().manual_seed(0)
    return [torch.randint(0, VOCAB, (32,), generator=g).tolist() for _ in range(4)]


def build(src, out, code, **overrides):
    precision = load_quant_config().precision(code)
    kwargs = {
        "ignore": ["lm_head"],
        "model_id": "test/tiny",
        "model_revision": "a" * 40,
        "calibration_ids": calibration_ids() if precision.needs_calibration else None,
        "calibration": CALIBRATION if precision.needs_calibration else None,
    }
    kwargs.update(overrides)
    return build_quantized_model(src, out, precision, **kwargs)


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    return tiny_model_dir(tmp_path_factory.mktemp("bf16") / "model")


@pytest.mark.parametrize(
    "code, method, bits, stored",
    [
        ("w4-awq", "awq", 4, "I32"),
        ("w4-gptq", "gptq", 4, "I32"),
        ("w3", "gptq", 3, "I32"),
        ("fp8", "fp8-dynamic", 8, "F8_E4M3"),
    ],
)
def test_builds_each_precision_with_a_manifest_and_a_bf16_lm_head(
    src, tmp_path, code, method, bits, stored
):
    out = tmp_path / code
    build(src, out, code)
    m = read_manifest(
        out, kind="quantized_model", expect={"precision": code, "lm_head_dtype": "bf16"}
    )
    assert m["quantization"]["tool"] == "llmcompressor" and m["quantization"]["method"] == method
    group = m["quantization"]["quantization_config"]["config_groups"]["group_0"]
    assert group["weights"]["num_bits"] == bits and m["quantization"]["ignore"] == ["lm_head"]
    assert m["calibration"] == (None if code == "fp8" else CALIBRATION)
    assert set(m["checkpoint_sha256"]) == {"model.safetensors"}
    assert {"config.json", "tokenizer.json", "model.safetensors"} <= set(m["files"])
    header = safetensors_header(out / "model.safetensors")
    q_proj = "model.layers.0.self_attn.q_proj."
    weight = header[q_proj + ("weight" if code == "fp8" else "weight_packed")]
    assert weight["dtype"] == stored
    assert (q_proj + "weight_zero_point" in header) == (code == "w4-awq")  # AWQ is asymmetric
    assert header["lm_head.weight"]["dtype"] == "BF16"
    assert not (tmp_path / f"{code}.partial").exists()


def test_refuses_an_existing_output_and_calibration_that_does_not_fit_the_method(src, tmp_path):
    (tmp_path / "w4-gptq").mkdir()
    with pytest.raises(FileExistsError, match="exists already"):
        build(src, tmp_path / "w4-gptq", "w4-gptq")
    with pytest.raises(ValueError, match="calibration"):
        build(src, tmp_path / "fp8", "fp8", calibration_ids=calibration_ids())


def test_lm_head_dtype_reads_the_weights_and_follows_tied_embeddings(tmp_path):
    untied = tiny_model_dir(tmp_path / "untied")
    tied = tiny_model_dir(tmp_path / "tied", tied=True)
    assert lm_head_dtype(untied) == "bf16"
    assert "lm_head.weight" not in safetensors_header(tied / "model.safetensors")
    assert lm_head_dtype(tied) == "bf16"
    config = json.loads((tied / "config.json").read_text())
    (tied / "config.json").write_text(json.dumps({**config, "tie_word_embeddings": False}))
    with pytest.raises(ValueError, match="no LM head"):
        lm_head_dtype(tied)
