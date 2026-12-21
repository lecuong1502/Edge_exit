"""Generate golden files from Hugging Face Transformers (docs/SPEC.md §6.8).

The reference is HF's own module code, run on the CPU in FP32 on the BF16 checkpoint weights
(upcast exactly), with a fixed thread count and deterministic algorithms. Each expected output
is also computed by the same HF code in BF16; the largest gap between the two paths, times
``TOLERANCE_SAFETY``, becomes the output's ``atol``. That is the error budget of a BF16 kernel
that is about as accurate as HF's BF16 path. ``softmax_entropy`` is the exception: its reference
is FP64, and its tolerance comes from two FP32 summation orders. ``sample`` has exact expected
outputs (sampled tokens), from HF's warpers and ``edgeexit.oracle.sampling``, and so does
``logit_hash``, from ``edgeexit.oracle.logit_hash``.

Op-case inputs are seeded NumPy draws, rounded to BF16, so a kernel sees exactly the values the
reference saw. Op cases use the layer-0 weights of the real checkpoint.

Offline only: this module never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from edgeexit.oracle import logit_hash, sampling
from edgeexit.oracle.golden import DTYPES, GoldenTensor, Role, write_tensor
from edgeexit.paths import DATA_DIR

if TYPE_CHECKING:
    from transformers import PreTrainedModel

SCHEMA_VERSION = 1
TOLERANCE_SAFETY = 4.0
INPUT_SEED = 0
SOFTMAX_REORDER_BLOCK = 32

OP_CASES = (
    "embedding",
    "rmsnorm",
    "rope",
    "rope_long",
    "attention_prefill",
    "attention_decode",
    "residual_add",
    "q_proj",
    "mlp",
    "lm_head",
    "softmax_entropy",
    "sample",
    "logit_hash",
)
QK_NORM_OP_CASES = ("q_norm",)  # After OP_CASES, for a model with QK-norm (Qwen3).
MODEL_TYPES = ("qwen2", "qwen3")

_CONFIG_FIELDS = (
    "model_type",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "rms_norm_eps",
    "max_position_embeddings",
    "tie_word_embeddings",
    "hidden_act",
)
_LIBRARIES = ("torch", "transformers", "numpy", "safetensors", "huggingface-hub")


class GoldenDirNotEmptyError(FileExistsError):
    """Raised instead of mixing new golden files with old ones."""


def default_output_dir(model_id: str) -> Path:
    """``<repo>/data/golden/<org>--<name>``: one golden set per model, wherever it runs from."""
    return DATA_DIR / "golden" / model_id.replace("/", "--")


# --- case description -------------------------------------------------------------------------


@dataclass
class _Expected:
    ref: np.ndarray  # the reference, stored as FP32
    lowp: np.ndarray  # same op on the comparison path (see the case's tolerance_basis)
    lowp_ref: np.ndarray | None = None  # what lowp is compared with; None means ref


@dataclass
class _Case:
    name: str
    op: str
    tolerance_basis: str  # "bf16" or "fp32-reorder"
    attrs: dict[str, Any] = field(default_factory=dict)
    # name -> GoldenTensor (input), str (HF parameter name), or _Expected
    tensors: dict[str, GoldenTensor | str | _Expected] = field(default_factory=dict)


# --- tensor helpers ---------------------------------------------------------------------------


def _rng(case_name: str) -> np.random.Generator:
    return np.random.default_rng([INPUT_SEED, zlib.crc32(case_name.encode())])


def _bf16_input(rng: np.random.Generator, shape: Sequence[int], scale: float = 1.0):
    """Seeded normal draw rounded to BF16: (GoldenTensor, torch BF16 tensor)."""
    x = torch.from_numpy(rng.standard_normal(shape, dtype=np.float32) * np.float32(scale))
    return _bf16_tensor(x.to(torch.bfloat16))


def _bf16_tensor(t: torch.Tensor, role: Role = Role.INPUT):
    bits = t.detach().contiguous().view(torch.int16).numpy().view(np.uint16).copy()
    return GoldenTensor(dtype="bf16", role=role, data=bits), t


def _param_tensor(t: torch.Tensor) -> GoldenTensor:
    """A parameter as BF16 if its values are exactly BF16, else as FP32 (a dequantized weight)."""
    if t.dtype == torch.bfloat16 or torch.equal(t, t.to(torch.bfloat16).to(t.dtype)):
        return _bf16_tensor(t.to(torch.bfloat16), Role.PARAM)[0]
    return GoldenTensor(dtype="f32", role=Role.PARAM, data=_f32(t))


def _int_input(values: Sequence[int]) -> GoldenTensor:
    return GoldenTensor(dtype="i32", role=Role.INPUT, data=np.asarray(values, DTYPES["i32"][1]))


def _f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.float32).contiguous().numpy().copy()


def _ref_and_lowp(f: Callable[[torch.nn.Module, torch.dtype], torch.Tensor], m16, m32) -> _Expected:
    """Run ``f`` on the FP32 reference model and on the BF16 model."""
    return _Expected(ref=_f32(f(m32, torch.float32)), lowp=_f32(f(m16, torch.bfloat16)))


# --- op cases ---------------------------------------------------------------------------------


def _head_dim(cfg) -> int:
    return getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads


def _op_cases(m16, m32, param_name: Callable[[torch.nn.Parameter], str]) -> list[_Case]:
    cfg = m16.config
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, _head_dim(cfg)
    hidden, vocab = cfg.hidden_size, cfg.vocab_size
    theta = float(cfg.rope_parameters["rope_theta"])
    hf = sys.modules[type(m16).__module__]  # The model's own modeling code.
    cases = []

    def layer0(m):
        return m.model.layers[0]

    # Embedding: an exact row gather, so its tolerance is zero.
    rng = _rng("embedding")
    ids = [0, 1, vocab - 1, *rng.integers(0, vocab, 5).tolist()]
    tid = torch.tensor(ids)
    cases.append(
        _Case(
            "embedding",
            "embedding",
            "bf16",
            tensors={
                "ids": _int_input(ids),
                "weight": param_name(m16.model.embed_tokens.weight),
                "y": _ref_and_lowp(lambda m, dt: m.model.embed_tokens(tid), m16, m32),
            },
        )
    )

    # RMSNorm, with a few outlier channels as real hidden states have.
    rng = _rng("rmsnorm")
    raw = rng.standard_normal((7, hidden), dtype=np.float32)
    raw[:, :4] *= 16
    x_t, x = _bf16_tensor(torch.from_numpy(raw).to(torch.bfloat16))
    norm = layer0(m16).input_layernorm
    cases.append(
        _Case(
            "rmsnorm",
            "rmsnorm",
            "bf16",
            attrs={"eps": float(norm.variance_epsilon)},
            tensors={
                "x": x_t,
                "weight": param_name(norm.weight),
                "y": _ref_and_lowp(lambda m, dt: layer0(m).input_layernorm(x.to(dt)), m16, m32),
            },
        )
    )

    # RoPE on [tokens, heads, head_dim], at the start of a sequence and near 32K.
    for name, start in (("rope", 0), ("rope_long", 32768 - 6)):
        rng = _rng(name)
        positions = list(range(start, start + 6))
        q_t, q = _bf16_input(rng, (6, nh, hd))
        k_t, k = _bf16_input(rng, (6, nkv, hd))
        pos = torch.tensor([positions])

        def rope(m, dt, which, q=q, k=k, pos=pos):
            qd, kd = q.to(dt), k.to(dt)
            cos, sin = m.model.rotary_emb(qd, pos)
            qo, ko = hf.apply_rotary_pos_emb(
                qd.transpose(0, 1)[None], kd.transpose(0, 1)[None], cos, sin
            )
            return (qo if which == "q" else ko)[0].transpose(0, 1)

        cases.append(
            _Case(
                name,
                "rope",
                "bf16",
                attrs={"theta": theta, "layout": "[tokens, heads, head_dim]", "style": "neox"},
                tensors={
                    "q": q_t,
                    "k": k_t,
                    "positions": _int_input(positions),
                    "q_out": _ref_and_lowp(lambda m, dt, f=rope: f(m, dt, "q"), m16, m32),
                    "k_out": _ref_and_lowp(lambda m, dt, f=rope: f(m, dt, "k"), m16, m32),
                },
            )
        )

    # Causal GQA attention on [tokens, heads, head_dim]: a prefill block and one decode step.
    for name, n_q, n_kv in (("attention_prefill", 9, 9), ("attention_decode", 1, 40)):
        rng = _rng(name)
        q_t, q = _bf16_input(rng, (n_q, nh, hd), 1.5)
        k_t, k = _bf16_input(rng, (n_kv, nkv, hd), 1.5)
        v_t, v = _bf16_input(rng, (n_kv, nkv, hd))
        q_positions = list(range(n_kv - n_q, n_kv))
        masked = torch.arange(n_kv)[None, :] > torch.tensor(q_positions)[:, None]
        scale = float(layer0(m16).self_attn.scaling)

        def attention(m, dt, q=q, k=k, v=v, masked=masked):
            attn = layer0(m).self_attn
            mask = torch.zeros(masked.shape, dtype=dt).masked_fill(masked, torch.finfo(dt).min)
            out, _ = hf.eager_attention_forward(
                attn,
                q.to(dt).transpose(0, 1)[None],
                k.to(dt).transpose(0, 1)[None],
                v.to(dt).transpose(0, 1)[None],
                mask[None, None],
                scaling=attn.scaling,
            )
            return out[0]  # It returns [batch, tokens, heads, head_dim]

        cases.append(
            _Case(
                name,
                "attention",
                "bf16",
                attrs={"scale": scale, "causal": True, "layout": "[tokens, heads, head_dim]"},
                tensors={
                    "q": q_t,
                    "k": k_t,
                    "v": v_t,
                    "q_positions": _int_input(q_positions),
                    "o": _ref_and_lowp(attention, m16, m32),
                },
            )
        )

    # Residual connection: hidden states plus a sublayer's output.
    rng = _rng("residual_add")
    h_t, h = _bf16_input(rng, (5, hidden), 4.0)
    x_t, x = _bf16_input(rng, (5, hidden))
    cases.append(
        _Case(
            "residual_add",
            "residual_add",
            "bf16",
            tensors={
                "residual": h_t,
                "x": x_t,
                "y": _ref_and_lowp(lambda m, dt, h=h, x=x: h.to(dt) + x.to(dt), m16, m32),
            },
        )
    )

    # A linear layer, with a bias if the model has one: the query projection.
    rng = _rng("q_proj")
    x_t, x = _bf16_input(rng, (5, hidden))
    q_proj = layer0(m16).self_attn.q_proj
    cases.append(
        _Case(
            "q_proj",
            "linear",
            "bf16",
            tensors={
                "x": x_t,
                "weight": param_name(q_proj.weight),
                **({"bias": param_name(q_proj.bias)} if q_proj.bias is not None else {}),
                "y": _ref_and_lowp(
                    lambda m, dt, x=x: layer0(m).self_attn.q_proj(x.to(dt)), m16, m32
                ),
            },
        )
    )

    # SwiGLU MLP: down(silu(gate(x)) * up(x)).
    rng = _rng("mlp")
    x_t, x = _bf16_input(rng, (5, hidden))
    mlp = layer0(m16).mlp
    cases.append(
        _Case(
            "mlp",
            "mlp",
            "bf16",
            attrs={"activation": cfg.hidden_act},
            tensors={
                "x": x_t,
                "gate_proj": param_name(mlp.gate_proj.weight),
                "up_proj": param_name(mlp.up_proj.weight),
                "down_proj": param_name(mlp.down_proj.weight),
                "y": _ref_and_lowp(lambda m, dt: layer0(m).mlp(x.to(dt)), m16, m32),
            },
        )
    )

    # LM head: logits = h @ W^T over the full vocabulary.
    rng = _rng("lm_head")
    h_t, h = _bf16_input(rng, (3, hidden))
    cases.append(
        _Case(
            "lm_head",
            "lm_head",
            "bf16",
            tensors={
                "h": h_t,
                "weight": param_name(m16.lm_head.weight),
                "logits": _ref_and_lowp(lambda m, dt: m.lm_head(h.to(dt)), m16, m32),
            },
        )
    )

    cases.append(_softmax_entropy_case(m32, hidden, vocab))
    cases.append(_sample_case(m32, hidden, vocab))
    cases.append(_logit_hash_case(m32, hidden, vocab))

    # QK-norm: RMSNorm over each head's queries, so its rows are [tokens * heads, head_dim].
    if hasattr(layer0(m16).self_attn, "q_norm"):
        rng = _rng("q_norm")
        x_t, x = _bf16_input(rng, (3 * nh, hd), 4.0)
        q_norm = layer0(m16).self_attn.q_norm
        cases.append(
            _Case(
                "q_norm",
                "rmsnorm",
                "bf16",
                attrs={"eps": float(q_norm.variance_epsilon)},
                tensors={
                    "x": x_t,
                    "weight": param_name(q_norm.weight),
                    "y": _ref_and_lowp(
                        lambda m, dt, x=x: layer0(m).self_attn.q_norm(x.to(dt)), m16, m32
                    ),
                },
            )
        )
    return cases


def _logit_hash_case(m32, hidden: int, vocab: int) -> _Case:
    """64-bit hashes of FP32 logit rows (``edgeexit.oracle.logit_hash``), exact.

    Rows: LM-head logits, the same with one logit's lowest bit flipped, and a row of special
    values (+-0, +-inf, NaN, subnormals), each a different hash.
    """
    rng = _rng("logit_hash")
    with torch.no_grad():
        z = _f32(m32.lm_head(torch.from_numpy(rng.standard_normal((2, hidden), np.float32))))
    flipped = z[0].copy()
    flipped.view(np.uint32)[int(rng.integers(vocab))] ^= np.uint32(1)
    special = rng.standard_normal(vocab).astype(np.float32)
    special[:6] = [0.0, -0.0, np.inf, -np.inf, np.nan, np.float32(1e-45)]
    rows = np.stack([z[0], z[1], flipped, special])
    hashes = [logit_hash.logit_hash(r) for r in rows]
    if len(set(hashes)) != len(hashes):
        raise RuntimeError("logit_hash case: two rows share a hash")
    return _Case(
        "logit_hash",
        "logit_hash",
        "exact",
        attrs={"reference": "edgeexit.oracle.logit_hash (NumPy uint64)"},
        tensors={
            "logits": GoldenTensor(dtype="f32", role=Role.INPUT, data=rows),
            "hash": GoldenTensor(
                dtype="i64",
                role=Role.EXPECTED,
                data=np.asarray(hashes, np.uint64).view(np.int64),
            ),
        },
    )


def _softmax_entropy_case(m32, hidden: int, vocab: int) -> _Case:
    """Log-sum-exp and entropy (nats) of FP32 logit rows, peaked to flat.

    The reference is FP64, rounded to FP32: over a full vocabulary, FP32 sums drift by several
    ulps, so an FP32 reference would reject a kernel that is more accurate than itself. The
    tolerance still comes from the gap between two FP32 summation orders.
    """
    rng = _rng("softmax_entropy")
    with torch.no_grad():
        model_rows = m32.lm_head(torch.from_numpy(rng.standard_normal((2, hidden), np.float32)))
    peaked = torch.from_numpy(rng.standard_normal(vocab, np.float32) * np.float32(0.5))
    peaked[int(rng.integers(vocab))] += 30.0
    flat = torch.from_numpy(rng.standard_normal(vocab, np.float32) * np.float32(1e-3))
    wide = torch.from_numpy(rng.standard_normal(vocab, np.float32) * np.float32(4.0))
    z = torch.cat([model_rows, peaked[None], flat[None], wide[None]]).contiguous()

    def stats(z: torch.Tensor, sum_last: Callable[[torch.Tensor], torch.Tensor]):
        m = z.max(-1, keepdim=True).values
        lse = m + torch.log(sum_last(torch.exp(z - m)))[:, None]
        log_p = z - lse
        return lse[:, 0], -sum_last(torch.exp(log_p) * log_p)

    def blocked_sum(t: torch.Tensor) -> torch.Tensor:
        # Another valid FP32 summation order, to measure how much order alone moves the result.
        return torch.stack([c.sum(-1) for c in t.split(SOFTMAX_REORDER_BLOCK, -1)], -1).sum(-1)

    lse_ref, ent_ref = stats(z.double(), lambda t: t.sum(-1))
    lse, ent = stats(z, lambda t: t.sum(-1))
    lse_b, ent_b = stats(z, blocked_sum)
    return _Case(
        "softmax_entropy",
        "softmax_entropy",
        "fp32-reorder",
        attrs={"entropy_unit": "nats", "reference_dtype": "float64"},
        tensors={
            "logits": GoldenTensor(dtype="f32", role=Role.INPUT, data=_f32(z)),
            "logsumexp": _Expected(ref=_f32(lse_ref), lowp=_f32(lse_b), lowp_ref=_f32(lse)),
            "entropy": _Expected(ref=_f32(ent_ref), lowp=_f32(ent_b), lowp_ref=_f32(ent)),
        },
    )


# (temperature, top_p, top_k, seed, query_id, branch_id, first position to try), one row each:
# greedy, the R1-Distill and Qwen3 main settings, plain sampling, top-1, a tiny nucleus, both
# truncations, and side branches with every key field at its largest.
_SAMPLE_ROWS = (
    (0.0, 1.0, 0, 0, 0, 0, 0),
    (0.6, 0.95, 0, 42, 7, 0, 100),
    (0.6, 0.95, 20, 42, 7, 0, 100),
    (1.0, 1.0, 0, 1, 0, 0, 5),
    (0.7, 1.0, 1, 3, 1, 0, 1),
    (1.0, 1e-4, 0, 5, 2, 0, 9),
    (1.3, 0.5, 50, 6, 3, 0, 2000),
    (
        0.6,
        0.95,
        0,
        2**64 - 1,
        2**32 - 1,
        sampling.side_branch_id(kind=2, variant=3, replica=1, fork_pos=999),
        1000,
    ),
    (
        0.6,
        0.95,
        0,
        12345,
        499,
        sampling.side_branch_id(kind=127, variant=255, replica=65535, fork_pos=2**32 - 2),
        2**32 - 8,
    ),
)
# Least distance from u to a CDF boundary, and from top_p to changing the kept set, both in
# probability: far wider than FP32 rounding in a sum over the kept tokens.
SAMPLE_MARGIN = 1e-5
SAMPLE_ATTEMPTS = 200


def _sample_case(m32, hidden: int, vocab: int) -> _Case:
    """Sampled tokens: HF's temperature, top-k, and top-p warpers, then an inverse CDF.

    Logits come from the LM head on random hidden states after the final norm, so the nucleus is
    a few hundred tokens, as in real decoding. The expected outputs are exact: a row's logits are
    redrawn until top_p is at least SAMPLE_MARGIN from changing the kept set, and its key moves to
    later positions until the draw is at least SAMPLE_MARGIN from every CDF boundary. A kernel
    with sums accurate to well under the margin then keeps the same tokens and draws the same one.
    """
    rng = _rng("sample")

    def attempts(what: str):
        yield from range(SAMPLE_ATTEMPTS)
        raise RuntimeError(f"sample case: no {what} within {SAMPLE_ATTEMPTS} attempts")

    z_rows, rows = [], []
    for temp, top_p, top_k, seed, query_id, branch_id, position in _SAMPLE_ROWS:
        top_p = float(np.float32(top_p))  # What a kernel reads.
        params = sampling.SamplingParams(temp, top_p, top_k)
        for _ in attempts("logits with a clear nucleus"):
            with torch.no_grad():
                h = torch.from_numpy(rng.standard_normal((1, hidden), np.float32))
                z = m32.lm_head(m32.model.norm(h))[0]
            if sampling.nucleus_margin(z, params) >= SAMPLE_MARGIN:
                break
        for _ in attempts("position whose draw is clear of the CDF boundaries"):
            key = {"seed": seed, "query_id": query_id, "branch_id": branch_id, "position": position}
            s = sampling.sample(z, params, **key)
            if s.margin >= SAMPLE_MARGIN:
                break
            position += 1
        z_rows.append(z)
        rows.append((temp, top_p, top_k, key, s))

    def column(values, dtype: str) -> GoldenTensor:
        data = np.asarray(values, np.uint64).view(np.int64) if dtype == "u64" else values
        name = "i64" if dtype == "u64" else dtype
        return GoldenTensor(dtype=name, role=Role.INPUT, data=np.asarray(data, DTYPES[name][1]))

    def expected(values, dtype: str) -> GoldenTensor:
        return GoldenTensor(
            dtype=dtype, role=Role.EXPECTED, data=np.asarray(values, DTYPES[dtype][1])
        )

    keys = [r[3] for r in rows]
    return _Case(
        "sample",
        "sample",
        "exact",
        attrs={
            "reference": "transformers warpers (FP32), inverse CDF in token-ID order (FP64)",
            "margin": SAMPLE_MARGIN,
        },
        tensors={
            "logits": GoldenTensor(dtype="f32", role=Role.INPUT, data=_f32(torch.stack(z_rows))),
            "temperature": column([r[0] for r in rows], "f32"),
            "top_p": column([r[1] for r in rows], "f32"),
            "top_k": column([r[2] for r in rows], "i32"),
            **{
                k: column([key[k] for key in keys], "u64")
                for k in ("seed", "query_id", "branch_id", "position")
            },
            "philox": expected([sampling.philox_words(**key) for key in keys], "i64"),
            "token": expected([r[4].token for r in rows], "i32"),
            "kept": expected([r[4].kept for r in rows], "i32"),
        },
    )


def _model_cases(m16, m32, prompts: Mapping[str, Sequence[int]]) -> list[_Case]:
    cases = []
    for name, ids in prompts.items():
        tid = torch.tensor([list(ids)])

        def hidden(m, dt, tid=tid):
            return m.model(input_ids=tid).last_hidden_state[0]

        def logits(m, dt, tid=tid):
            return m.lm_head(m.model(input_ids=tid).last_hidden_state)[0]

        cases.append(
            _Case(
                f"model/{name}",
                "model",
                "bf16",
                attrs={"num_tokens": len(ids), "hidden": "last layer, after the final norm"},
                tensors={
                    "ids": _int_input(ids),
                    "logits": _ref_and_lowp(logits, m16, m32),
                    "hidden": _ref_and_lowp(hidden, m16, m32),
                },
            )
        )
    return cases


# --- writing ----------------------------------------------------------------------------------


def _check_supported(model) -> None:
    cfg = model.config
    if cfg.model_type not in MODEL_TYPES:
        raise NotImplementedError(f"golden files support {MODEL_TYPES}, not {cfg.model_type!r}")
    if cfg.rope_parameters.get("rope_type", "default") != "default" or cfg.hidden_act != "silu":
        raise NotImplementedError("golden files support default RoPE and SiLU only")
    not_bf16 = [n for n, p in model.named_parameters() if p.dtype != torch.bfloat16]
    if not_bf16:
        raise ValueError(f"expected a BF16 checkpoint; not BF16: {not_bf16[:3]}")
    if model.model.rotary_emb.inv_freq.dtype != torch.float32:
        raise ValueError("rotary inv_freq must stay FP32, as from_pretrained leaves it")


def _library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for lib in _LIBRARIES:
        try:
            versions[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            versions[lib] = "not installed"
    return versions


def _expected_tensor(item: _Expected, basis: str) -> tuple[GoldenTensor, dict[str, float]]:
    """The expected output with tolerances from the measured comparison-path error."""
    lowp_ref = item.ref if item.lowp_ref is None else item.lowp_ref
    diff = np.abs(lowp_ref.astype(np.float64) - item.lowp.astype(np.float64))
    max_err = float(diff.max()) if diff.size else 0.0
    mean_err = float(diff.mean()) if diff.size else 0.0
    stats = {"lowp_max_abs_err": max_err, "lowp_mean_abs_err": mean_err}
    floor = 0.0
    if basis == "fp32-reorder":
        # One FP32 ulp of the largest value: another summation order can move a result that
        # far even when the two orders measured here happen to agree.
        floor = float(np.spacing(np.abs(item.ref).max())) if diff.size else 0.0
        stats["atol_floor"] = floor
    t = GoldenTensor(
        dtype="f32",
        role=Role.EXPECTED,
        data=item.ref,
        atol=TOLERANCE_SAFETY * max(max_err, floor),
        mean_atol=TOLERANCE_SAFETY * max(mean_err, floor),
    )
    return t, stats


def _write_cases(cases: list[_Case], out: Path, params: dict[str, torch.Tensor]) -> list[dict]:
    written_params: dict[str, str] = {}
    index_cases = []
    for case in cases:
        entries = []
        for tname, item in case.tensors.items():
            extra: dict[str, Any] = {}
            if isinstance(item, str):  # HF parameter, shared between cases
                rel = f"params/{item}.bin"
                t = _param_tensor(params[item])
                if item not in written_params:
                    written_params[item] = write_tensor(out / rel, t)
                sha = written_params[item]
                extra["param_name"] = item
            else:
                rel = f"{case.name}/{tname}.bin"
                if isinstance(item, _Expected):
                    t, extra = _expected_tensor(item, case.tolerance_basis)
                else:
                    t = item
                sha = write_tensor(out / rel, t)
            entries.append(
                {
                    "name": tname,
                    "file": rel,
                    "role": t.role.name.lower(),
                    "dtype": t.dtype,
                    "shape": list(t.data.shape),
                    "atol": t.atol,
                    "rtol": t.rtol,
                    "mean_atol": t.mean_atol,
                    "sha256": sha,
                    **extra,
                }
            )
        index_cases.append(
            {
                "name": case.name,
                "op": case.op,
                "tolerance_basis": case.tolerance_basis,
                "attrs": case.attrs,
                "tensors": entries,
            }
        )
    return index_cases


def generate_golden(
    model: PreTrainedModel,
    prompts: Mapping[str, Sequence[int]],
    out: str | Path,
    *,
    provenance: Mapping[str, Any],
    threads: int,
    reference: PreTrainedModel | None = None,
    weights_dtype: str = "bfloat16",
    linear_attrs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write every op case and one model case per prompt to ``out``; return the index.

    ``model`` is a BF16 HF causal LM as ``from_pretrained`` loads it; it is switched to eager
    attention. ``provenance`` must hold ``model_id`` and ``model_revision`` and is copied into
    the index. ``out`` must be missing or empty.

    ``reference`` is the FP32 reference model, by default ``model`` upcast exactly. A quantized
    checkpoint passes its own (``edgeexit.oracle.quantized``), whose dequantized weights BF16
    cannot hold; the parameter files then come from it, in FP32 where they must.
    ``weights_dtype`` describes the weights for the index, and ``linear_attrs`` are added to the
    attrs of the cases whose layers are quantized (``linear`` and ``mlp``).
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise GoldenDirNotEmptyError(f"{out} is not empty; remove it or choose another --out")
    if not {"model_id", "model_revision"} <= set(provenance):
        raise ValueError("provenance needs model_id and model_revision")
    _check_supported(model)

    prev_threads = torch.get_num_threads()
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    try:
        model.set_attn_implementation("eager")
        if reference is None:
            m32 = copy.deepcopy(model).float().eval()
        else:
            reference.set_attn_implementation("eager")
            m32 = reference.eval()
        model.eval()
        names = {id(p): n for n, p in model.named_parameters()}
        ref_params = dict(m32.named_parameters()) if reference is not None else {}
        params: dict[str, torch.Tensor] = {}

        def param_name(p: torch.nn.Parameter) -> str:
            name = names[id(p)]
            params[name] = ref_params.get(name, p)
            return name

        with torch.inference_mode():
            cases = _op_cases(model, m32, param_name) + _model_cases(model, m32, prompts)
            for case in cases:
                if case.op in ("linear", "mlp"):
                    case.attrs = {**case.attrs, **(linear_attrs or {})}
            index_cases = _write_cases(cases, out, params)
    finally:
        torch.set_num_threads(prev_threads)
        torch.use_deterministic_algorithms(prev_det)

    cfg = model.config
    index = {
        "schema_version": SCHEMA_VERSION,
        "kind": "golden",
        **provenance,
        "config": {k: getattr(cfg, k, None) for k in _CONFIG_FIELDS}
        | {"head_dim": _head_dim(cfg), "rope_theta": float(cfg.rope_parameters["rope_theta"])},
        "reference": {
            "framework": "transformers",
            "device": "cpu",
            "weights_dtype": weights_dtype,
            "compute_dtype": "float32",
            "attn_implementation": "eager",
            "torch_num_threads": threads,
            "deterministic_algorithms": True,
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "tolerance_rule": "every |actual - expected| <= atol + rtol * |expected|, "
            "and mean |actual - expected| <= mean_atol",
            "tolerance_safety": TOLERANCE_SAFETY,
            "input_seed": INPUT_SEED,
        },
        "libraries": _library_versions(),
        "cases": index_cases,
    }
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def replace_golden(
    model: PreTrainedModel,
    prompts: Mapping[str, Sequence[int]],
    out: str | Path,
    *,
    provenance: Mapping[str, Any],
    threads: int,
    **kwargs: Any,
) -> dict[str, Any]:
    """Like ``generate_golden`` (``kwargs`` go to it), but replace an existing set at ``out``.

    The new set is written beside ``out`` first; the old set is removed only after the new one
    is complete, so a failed run leaves the old set untouched.
    """
    out = Path(out)
    staging = out.with_name(out.name + ".partial")
    retired = out.with_name(out.name + ".old")
    for leftover in (staging, retired):
        if leftover.exists():
            raise GoldenDirNotEmptyError(f"{leftover} is left from an earlier run; remove it")
    try:
        index = generate_golden(
            model, prompts, staging, provenance=provenance, threads=threads, **kwargs
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if out.exists():
        out.rename(retired)
    staging.rename(out)
    shutil.rmtree(retired, ignore_errors=True)
    return index


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()
