"""The logit hash, NanoInfer's ``kernels::logit_hash`` (docs/SPEC.md §4.7), in NumPy.

hash = mix64(vocab + sum over i of mix64((i << 32) | bits(logits[i]))) mod 2^64, where mix64 is
SplitMix64's finalizer. It is written from that definition, independently of the C++ code, so
that the golden case checks the kernel against a second implementation.
"""

from __future__ import annotations

import numpy as np

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def mix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64's finalizer, elementwise on uint64 (wrapping)."""
    x = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        x = x ^ (x >> np.uint64(30))
        x = x * _M1
        x = x ^ (x >> np.uint64(27))
        x = x * _M2
        return x ^ (x >> np.uint64(31))


def logit_hash(row: np.ndarray) -> int:
    """The hash of one row of FP32 logits, as an unsigned 64-bit integer."""
    bits = np.ascontiguousarray(row, np.float32).view(np.uint32).astype(np.uint64)
    index = np.arange(bits.size, dtype=np.uint64)
    terms = mix64((index << np.uint64(32)) | bits)
    with np.errstate(over="ignore"):
        total = terms.sum(dtype=np.uint64) + np.uint64(bits.size)
    return int(mix64(total))
