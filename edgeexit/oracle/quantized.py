"""Reference weights of a quantized model for golden files (docs/SPEC.md §6.8, issue #15).

A quantized model from ``edgeexit.quant`` is in llm-compressor's compressed-tensors format. This
module reads it without the library, from the layout the format defines, so that the golden
files do not rest on the code under test's own dequantization:

- ``pack-quantized`` (W4, W3): ``weight_packed`` is int32 ``[out, ceil(in * bits / 32)]``. In
  each row, element ``i`` takes bits ``[i * bits, (i + 1) * bits)`` of the row's words read as
  one little-endian bit stream, and is stored as ``q + 2**(bits - 1)``, so ``q`` is signed.
  ``weight_scale`` is ``[out, in / group]``. An asymmetric model also has
  ``weight_zero_point``, packed the same way but down its columns (``[ceil(out * bits / 32),
  in / group]``). The weight is ``(q - zero_point) * scale`` per group.
- ``float-quantized`` (FP8): ``weight`` is FP8 E4M3 ``[out, in]`` and ``weight_scale`` is
  ``[out, 1]``; the weight is ``weight * scale``.

Both products are exact in FP32: a difference of two 4-bit integers, or an E4M3 value, times
a BF16 scale needs at most 13 significant bits, where FP32 has 24. The FP32 reference model
therefore uses the model's weights exactly; the BF16 comparison model, which gives the
tolerances, uses them rounded to BF16, as a kernel that dequantizes to BF16 would.

An FP8 model also quantizes the input of each such layer per token at run time
(``fp8_input``, in BF16 as compressed-tensors does it); both models do so.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

FP8_MAX = 448.0  # largest finite FP8 E4M3 value


def unpack_rows(packed: np.ndarray, bits: int, count: int) -> np.ndarray:
    """The ``count`` signed ``bits``-bit integers of each row of int32 ``packed``."""
    words = packed.astype(np.uint32)
    stream = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")  # [rows, 32 * n]
    fields = stream[:, : count * bits].reshape(len(packed), count, bits).astype(np.int32)
    unsigned = (fields << np.arange(bits, dtype=np.int32)).sum(axis=2)
    return unsigned - (1 << (bits - 1))


def dequantize(
    tensors: dict[str, torch.Tensor], prefix: str, weights: dict[str, Any]
) -> torch.Tensor:
    """The FP32 weight of the quantized Linear layer ``prefix`` (its names end in ``.``)."""
    scale = tensors[prefix + "weight_scale"].to(torch.float32)
    if weights["type"] == "float":
        return tensors[prefix + "weight"].to(torch.float32) * scale
    bits, group = weights["num_bits"], weights["group_size"]
    out_features, in_features = (int(v) for v in tensors[prefix + "weight_shape"].tolist())
    q = unpack_rows(tensors[prefix + "weight_packed"].numpy(), bits, in_features)
    q = torch.from_numpy(q).to(torch.float32)
    zero = torch.zeros_like(scale)
    if prefix + "weight_zero_point" in tensors:
        packed_cols = tensors[prefix + "weight_zero_point"].numpy().T.copy()
        zero = torch.from_numpy(unpack_rows(packed_cols, bits, out_features).T.copy()).float()
    groups = in_features // group
    q = q.view(out_features, groups, group)
    return ((q - zero.view(out_features, groups, 1)) * scale.view(out_features, groups, 1)).view(
        out_features, in_features
    )


def fp8_input(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token FP8 quantization of a Linear layer's input, as compressed-tensors does it.

    Every step is in BF16, on the input rounded to BF16, as the model's activations are:
    s = BF16(max|x| / 448), or BF16's epsilon 2**-7 for a zero row; y = BF16(x / s), clamped to
    [-448, 448] and rounded to E4M3 nearest-even; the layer reads BF16(y * s). The result is
    returned in the input's dtype, so the FP32 reference reads the same values exactly.
    """
    xb = x.to(torch.bfloat16)
    s = xb.abs().amax(dim=-1, keepdim=True) / FP8_MAX
    s = torch.where(s == 0, torch.full_like(s, torch.finfo(torch.bfloat16).eps), s)
    y = (xb / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(torch.bfloat16)
    return (y * s).to(x.dtype)


def _quantized_layers(qcfg: dict[str, Any], names: set[str]) -> dict[str, dict[str, Any]]:
    """Each quantized Linear layer's name prefix -> its scheme's weights and input settings."""
    if len(qcfg["config_groups"]) != 1:
        raise NotImplementedError("one quantization group only")
    (group,) = qcfg["config_groups"].values()
    prefixes = {n.rsplit(".", 1)[0] + "." for n in names if n.endswith(".weight_scale")}
    return {p: group for p in prefixes}


def reference_models(model_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    """The BF16 comparison model, the FP32 reference model, and what they assume.

    Both are the model's architecture without its quantization config, as Transformers
    builds it, with every quantized Linear layer's weight dequantized (exactly for FP32,
    rounded for BF16) and, for FP8, a hook that quantizes the layer's input.
    """
    import transformers
    from safetensors.torch import load_file

    config = json.loads((model_dir / "config.json").read_text())
    qcfg = config.pop("quantization_config")
    tensors: dict[str, torch.Tensor] = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        tensors.update(load_file(f))
    layers = _quantized_layers(qcfg, set(tensors))

    state: dict[str, torch.Tensor] = {}
    for prefix, group in layers.items():
        state[prefix + "weight"] = dequantize(tensors, prefix, group["weights"])
    suffixes = ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point")
    for name, t in tensors.items():
        if not any(name == p + s for p in layers for s in suffixes) and name not in state:
            state[name] = t.to(torch.float32)

    hf_config = transformers.AutoConfig.for_model(**config)
    m32 = transformers.AutoModelForCausalLM.from_config(hf_config, dtype=torch.float32)
    missing, unexpected = m32.load_state_dict(state, strict=False)
    missing = [k for k in missing if not (k == "lm_head.weight" and hf_config.tie_word_embeddings)]
    if missing or unexpected:
        raise ValueError(f"{model_dir}: missing {missing[:3]}, unexpected {unexpected[:3]}")
    if hf_config.tie_word_embeddings:
        m32.tie_weights()
    m16 = copy.deepcopy(m32)
    for p in m16.parameters():  # parameters only: RoPE's inv_freq stays FP32
        p.data = p.data.to(torch.bfloat16)

    fp8 = (group := next(iter(layers.values())))["input_activations"] is not None
    if fp8:
        a = group["input_activations"]
        if (a["type"], a["num_bits"], a["strategy"], a["dynamic"]) != ("float", 8, "token", True):
            raise NotImplementedError(f"input quantization {a} is not dynamic per-token FP8")
        for m in (m16, m32):
            for name, module in m.named_modules():
                if name + "." in layers:
                    module.register_forward_pre_hook(lambda _m, args: (fp8_input(args[0]),))
    info = {
        "weights": "dequantized from the quantized model: exact in FP32 for the reference, "
        "rounded to BF16 for the comparison path",
        "quantized_layers": len(layers),
        "input_quantization": "dynamic per-token FP8 E4M3, computed in BF16 as "
        "compressed-tensors does (fp8_input)"
        if fp8
        else None,
    }
    return m16.eval(), m32.eval(), info


def fp8_input_fixture() -> str:
    """``nanoinfer/tests/data/fp8_input.json``: rows of BF16 bits and what ``fp8_input`` gives.

    The C++ rule (``nanoinfer/kernels/fp8.h``) must reproduce it bit for bit. To rewrite it::

        python -c "from edgeexit.oracle.quantized import *; print(fp8_input_fixture(), end='')"
    """
    rng = np.random.default_rng(18)

    def normal(scale: float) -> np.ndarray:
        return (rng.standard_normal(64) * scale).astype(np.float32)

    halves = np.arange(1, 65, dtype=np.float32) / 2
    rows = {
        "unit": normal(1.0),
        "large": normal(1e4),
        "small": normal(1e-6),
        "wide range": normal(1.0) * np.exp2(rng.integers(-20, 6, 64)).astype(np.float32),
        "one outlier": np.append(normal(1e-2)[:63], np.float32(300.0)),
        "scale 1, ties": np.append(halves[:63] * 1.0625, np.float32(448.0)),
        "scale 1, subnormal": np.append(halves[:63] * np.float32(2**-9), np.float32(448.0)),
        "zero": np.zeros(64, np.float32),
        "scale rounds to 0": np.array([1e-40, -1e-40, 0.0, 5e-39], np.float32),
        "largest BF16": np.array([3.3895314e38, -1e38, 1.0, 0.0], np.float32),
    }
    lines = []
    for name, x in rows.items():
        xb = torch.from_numpy(x).to(torch.bfloat16)
        y = fp8_input(xb[None].to(torch.float32))[0].to(torch.bfloat16)
        bits = [t.view(torch.int16).to(torch.int32).bitwise_and(0xFFFF).tolist() for t in (xb, y)]
        lines.append(f'  {{"name": {json.dumps(name)}, "x": {bits[0]}, "y": {bits[1]}}}')
    return '{"rows": [\n' + ",\n".join(lines) + "\n]}\n"
