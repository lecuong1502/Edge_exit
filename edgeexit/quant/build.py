"""Build one quantized model with llm-compressor (docs/SPEC.md §4.2, issue #15).

The output is a Hugging Face model directory in llm-compressor's compressed-tensors format,
with the source's tokenizer and a ``manifest.json`` of kind ``quantized_model``. The manifest
records the tool and its version, the method and the quantization settings as written into
``config.json``, the calibration data, and the dtype the LM head was left at, read from the
weight files themselves (Part G depends on it: RESEARCH_PLAN.md §6.3).
"""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from edgeexit.manifest import file_sha256, new_manifest, write_manifest
from edgeexit.quant.config import Precision

TOOL = "llmcompressor"
LIBRARIES = ("torch", "transformers", "llmcompressor", "compressed-tensors", "datasets")

# safetensors dtype names, spelled as manifests spell dtypes.
_DTYPES = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3"}


def safetensors_header(path: Path) -> dict[str, Any]:
    """The JSON header of a safetensors file: tensor name -> dtype, shape, offsets."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(size))


def lm_head_dtype(model_dir: Path) -> str:
    """The dtype of the LM head's weights in ``model_dir``, as stored.

    A tied LM head is the embedding matrix. An integer-quantized one is ``int<bits>``.
    """
    tensors: dict[str, Any] = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        tensors.update(safetensors_header(f))
    config = json.loads((model_dir / "config.json").read_text())
    if "lm_head.weight" in tensors:
        return _DTYPES[tensors["lm_head.weight"]["dtype"]]
    if "lm_head.weight_packed" in tensors:
        groups = config["quantization_config"]["config_groups"].values()
        bits = {g["weights"]["num_bits"] for g in groups}
        if len(bits) != 1:
            raise ValueError(f"{model_dir}: cannot tell the LM head's bits among {bits}")
        return f"int{bits.pop()}"
    if config.get("tie_word_embeddings") and "model.embed_tokens.weight" in tensors:
        return _DTYPES[tensors["model.embed_tokens.weight"]["dtype"]]
    raise ValueError(f"{model_dir}: found no LM head weights")


def recipe(precision: Precision, ignore: Sequence[str]) -> Any:
    """The llm-compressor modifiers that quantize every Linear layer but ``ignore``."""
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

    if precision.method == "fp8-dynamic":
        return QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=list(ignore))
    weights = QuantizationArgs(
        num_bits=precision.num_bits,
        type="int",
        symmetric=precision.symmetric,
        strategy="group",
        group_size=precision.group_size,
    )
    groups = {"group_0": QuantizationScheme(targets=["Linear"], weights=weights)}
    if precision.method == "gptq":
        return GPTQModifier(config_groups=groups, ignore=list(ignore))
    import torch
    from llmcompressor.modifiers.transform.awq import AWQModifier

    # AWQ scales the weights first, with its default settings; then they are rounded. Its
    # cached activations stay on the CPU: the inputs of one layer's down_proj alone (128 x 2048
    # tokens x 8960 channels in BF16) would fill a 6 GB GPU.
    return [
        AWQModifier(offload_device=torch.device("cpu")),
        QuantizationModifier(config_groups=groups, ignore=list(ignore)),
    ]


def _versions() -> dict[str, str]:
    import platform

    versions = {"python": platform.python_version()}
    for lib in LIBRARIES:
        versions[lib] = importlib.metadata.version(lib)
    return versions


def build_quantized_model(
    model_dir: Path,
    out: Path,
    precision: Precision,
    *,
    ignore: Sequence[str],
    model_id: str,
    model_revision: str,
    calibration_ids: Sequence[Sequence[int]] | None,
    calibration: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Quantize the BF16 model in ``model_dir`` into ``out`` and return its manifest.

    ``calibration_ids`` are the token windows the method calibrates on, described by
    ``calibration`` for the manifest; both are None for a method that needs none. The model is
    written to ``<out>.partial`` and renamed when its manifest is written, so an interrupted
    build never looks complete. Refuses an existing ``out``.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if out.exists():
        raise FileExistsError(f"{out} exists already; remove it to build it again")
    if precision.needs_calibration != (calibration_ids is not None):
        raise ValueError(f"{precision.code} needs calibration data: {precision.needs_calibration}")
    partial = out.with_name(out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)

    from llmcompressor import oneshot
    from llmcompressor.utils.dev import load_context

    # Loaded without Transformers' hub kernels, which llm-compressor's hooks cannot see through.
    with load_context():
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
    kwargs: dict[str, Any] = {}
    if calibration_ids is not None:
        from datasets import Dataset

        rows = [list(map(int, ids)) for ids in calibration_ids]
        kwargs = {
            "dataset": Dataset.from_dict(
                {"input_ids": rows, "attention_mask": [[1] * len(r) for r in rows]}
            ),
            "num_calibration_samples": len(rows),
            "max_seq_length": max(len(r) for r in rows),
            "shuffle_calibration_samples": False,  # the windows are drawn at random already
        }
    oneshot(model=model, processor=tokenizer, recipe=recipe(precision, ignore), **kwargs)
    model.save_pretrained(partial, save_compressed=True)
    tokenizer.save_pretrained(partial)

    config = json.loads((partial / "config.json").read_text())
    manifest = new_manifest(
        "quantized_model",
        model_id=model_id,
        model_revision=model_revision,
        precision=precision.code,
        lm_head_dtype=lm_head_dtype(partial),
        checkpoint_sha256={p.name: file_sha256(p) for p in sorted(partial.glob("*.safetensors"))},
        quantization={
            "tool": TOOL,
            "version": importlib.metadata.version(TOOL),
            "method": precision.method,
            "ignore": list(ignore),
            "quantization_config": config["quantization_config"],
        },
        calibration=dict(calibration) if calibration is not None else None,
        libraries=_versions(),
    )
    files = sorted(p.name for p in partial.iterdir() if p.is_file())
    written = write_manifest(partial, manifest, files=files)
    partial.rename(out)
    return written
