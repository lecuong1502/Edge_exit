"""Reference for NanoInfer's sampler (docs/SPEC.md §4.3, ADR-0003, ADR-0009).

Draws come from Philox-4x32-10. The key is the 64-bit seed, low word first. The counter is
(query_id, position, branch_id low word, branch_id high word), where position is the absolute
position of the token being drawn. A draw gives u = (first output word >> 8) / 2**24, in [0, 1).

The logits are processed by Hugging Face's own warpers, in the order HF applies them:
temperature, then top-k (0 = off), then top-p (1 = off). Temperature 0 is greedy: the first
largest logit. The token is then the inverse CDF of u over the kept tokens, taken in token-ID
order, in FP64.

Offline only: this module never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

MASK32 = 0xFFFFFFFF
_M0, _M1 = 0xD2511F53, 0xCD9E8D57  # Philox multipliers
_W0, _W1 = 0x9E3779B9, 0xBB67AE85  # Weyl key increments
ROUNDS = 10


def philox4x32_10(counter: Sequence[int], key: Sequence[int]) -> tuple[int, int, int, int]:
    """Philox-4x32 with 10 rounds: four 32-bit counter words and two key words in, four out."""
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for r in range(ROUNDS):
        if r:
            k0, k1 = (k0 + _W0) & MASK32, (k1 + _W1) & MASK32
        p0, p1 = _M0 * c0, _M1 * c2
        c0, c1, c2, c3 = (p1 >> 32) ^ c1 ^ k0, p1 & MASK32, (p0 >> 32) ^ c3 ^ k1, p0 & MASK32
    return c0, c1, c2, c3


def side_branch_id(*, kind: int, variant: int, replica: int, fork_pos: int) -> int:
    """`1<<63 | kind<<56 | variant<<48 | replica<<32 | fork_pos` (SPEC §4.3); the main is 0."""
    for name, value, bits in (
        ("kind", kind, 7),
        ("variant", variant, 8),
        ("replica", replica, 16),
        ("fork_pos", fork_pos, 32),
    ):
        if not 0 <= value < 1 << bits:
            raise ValueError(f"{name} {value} does not fit in {bits} bits")
    return 1 << 63 | kind << 56 | variant << 48 | replica << 32 | fork_pos


def philox_words(seed: int, query_id: int, branch_id: int, position: int) -> tuple[int, ...]:
    """The four output words for one draw."""
    counter = (query_id, position, branch_id & MASK32, branch_id >> 32)
    return philox4x32_10(counter, (seed & MASK32, seed >> 32))


def uniform(seed: int, query_id: int, branch_id: int, position: int) -> float:
    """The draw for one token, in [0, 1), with 24 bits: exact in FP32 and FP64."""
    return (philox_words(seed, query_id, branch_id, position)[0] >> 8) / 2**24


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0  # 0 means greedy
    top_p: float = 1.0  # 1 means off
    top_k: int = 0  # 0 means off


def kept_tokens(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """The tokens HF's warpers keep for one FP32 row of logits: a boolean mask."""
    from transformers.generation.logits_process import (
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    if params.temperature == 0.0:
        mask = torch.zeros(logits.shape, dtype=torch.bool)
        mask[int(logits.argmax())] = True
        return mask
    scores = logits.float()[None]
    ids = torch.zeros((1, 1), dtype=torch.long)
    scores = TemperatureLogitsWarper(params.temperature)(ids, scores)
    if params.top_k > 0:
        scores = TopKLogitsWarper(params.top_k)(ids, scores)
    if params.top_p < 1.0:
        scores = TopPLogitsWarper(params.top_p)(ids, scores)
    return torch.isfinite(scores[0])


def nucleus_margin(logits: torch.Tensor, params: SamplingParams) -> float:
    """How far top_p is from changing the kept set: the smaller distance from top_p to the kept
    mass with and without its least likely token (renormalized over the top-k set, in FP64).

    0 if a token outside the kept set ties with the least likely kept one, since HF may keep any
    part of a tie. inf when top-p is off.
    """
    if params.temperature == 0.0 or params.top_p >= 1.0:
        return float("inf")
    kept = kept_tokens(logits, params)
    top_k = kept_tokens(logits, SamplingParams(params.temperature, 1.0, params.top_k))
    scaled = (logits.float() / params.temperature).double()
    q = torch.where(top_k, torch.exp(scaled - scaled.max()), 0.0)
    q = q / q.sum()
    least = q[kept].min()
    if bool((q[top_k & ~kept] >= least).any()):
        return 0.0
    mass = q[kept].sum()
    return float(min(mass - params.top_p, params.top_p - (mass - least)))


@dataclass(frozen=True)
class Sample:
    token: int
    kept: int  # how many tokens were left after temperature, top-k, and top-p
    u: float
    margin: float  # distance from u to the nearest CDF boundary between kept tokens


def sample(
    logits: torch.Tensor,
    params: SamplingParams,
    *,
    seed: int,
    query_id: int,
    branch_id: int,
    position: int,
) -> Sample:
    """Draw the token at `position` from one FP32 row of logits."""
    return draw(logits, params, uniform(seed, query_id, branch_id, position))


def draw(logits: torch.Tensor, params: SamplingParams, u: float) -> Sample:
    """The token that `u` in [0, 1) picks from one FP32 row of logits."""
    kept = kept_tokens(logits, params)
    if params.temperature == 0.0:
        return Sample(int(kept.nonzero()[0, 0]), 1, u, 1.0)
    scaled = logits.double() / params.temperature
    p = torch.where(kept, torch.exp(scaled - scaled[kept].max()), 0.0)
    cdf = (p / p.sum()).cumsum(0)
    token = min(
        int(
            torch.searchsorted(
                cdf, torch.tensor(u, dtype=torch.float64, device=cdf.device), right=True
            )
        ),
        int(kept.nonzero()[-1, 0]),
    )
    margin = float((cdf[kept] - u).abs().min())
    return Sample(token, int(kept.sum()), u, margin)
