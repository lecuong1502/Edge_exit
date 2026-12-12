"""Read and write golden tensor files (docs/SPEC.md §6.8).

One file holds one tensor. A fixed little-endian binary header comes first, so a C++ test
can read the file without a JSON parser:

    offset  size  field
    0       4     magic b"EEGT"
    4       4     u32 format version (1)
    8       4     u32 dtype code (1 = f32, 2 = bf16, 3 = i32, 4 = i64)
    12      4     u32 ndim (0..8)
    16      4     u32 role (0 = input, 1 = parameter, 2 = expected output)
    20      4     u32 reserved (0)
    24      8     f64 atol
    32      8     f64 rtol
    40      8     f64 mean_atol
    48      8*n   u64 dims, outermost first
    ...           payload: row-major, little-endian, no padding

An expected output matches when |actual - expected| <= atol + rtol * |expected| holds for
every element, and the mean of |actual - expected| over all elements is <= mean_atol. The
first bound catches a large local error; the second catches a small systematic drift that a
loose per-element bound lets through. Inputs and parameters carry zero tolerances.

BF16 tensors are held in Python as ``np.uint16`` arrays of raw bits, because NumPy has no
BF16 type.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

MAGIC = b"EEGT"
FORMAT_VERSION = 1
HEADER_FIXED_BYTES = 48
MAX_NDIM = 8

_FIXED = struct.Struct("<4s5I3d")
assert _FIXED.size == HEADER_FIXED_BYTES

# name -> (code, little-endian NumPy dtype)
DTYPES: dict[str, tuple[int, np.dtype]] = {
    "f32": (1, np.dtype("<f4")),
    "bf16": (2, np.dtype("<u2")),
    "i32": (3, np.dtype("<i4")),
    "i64": (4, np.dtype("<i8")),
}
_BY_CODE = {code: (name, np_dtype) for name, (code, np_dtype) in DTYPES.items()}


class Role(IntEnum):
    INPUT = 0
    PARAM = 1
    EXPECTED = 2


class GoldenFormatError(ValueError):
    """Raised when bytes do not form a valid golden tensor file."""


@dataclass(frozen=True)
class GoldenTensor:
    dtype: str
    role: Role
    data: np.ndarray
    atol: float = 0.0
    rtol: float = 0.0
    mean_atol: float = 0.0

    def __post_init__(self) -> None:
        if self.dtype not in DTYPES:
            raise ValueError(f"unknown dtype {self.dtype!r}; expected one of {sorted(DTYPES)}")
        expected = DTYPES[self.dtype][1]
        if self.data.dtype.newbyteorder("<") != expected:
            raise ValueError(
                f"array dtype {self.data.dtype} does not match declared dtype {self.dtype}"
            )
        if self.data.ndim > MAX_NDIM:
            raise ValueError(f"ndim {self.data.ndim} exceeds {MAX_NDIM}")
        tolerances = (("atol", self.atol), ("rtol", self.rtol), ("mean_atol", self.mean_atol))
        for name, value in tolerances:
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"tolerance {name}={value} must be finite and >= 0")
        if self.role is not Role.EXPECTED and any(value for _, value in tolerances):
            raise ValueError("only expected outputs may carry a tolerance")


def encode(t: GoldenTensor) -> bytes:
    code, np_dtype = DTYPES[t.dtype]
    header = _FIXED.pack(
        MAGIC, FORMAT_VERSION, code, t.data.ndim, int(t.role), 0, t.atol, t.rtol, t.mean_atol
    )
    dims = struct.pack(f"<{t.data.ndim}Q", *t.data.shape)
    payload = np.ascontiguousarray(t.data, dtype=np_dtype).tobytes()
    return header + dims + payload


def decode(raw: bytes) -> GoldenTensor:
    if len(raw) < HEADER_FIXED_BYTES:
        raise GoldenFormatError(f"file too short for a header ({len(raw)} bytes)")
    magic, version, code, ndim, role, _reserved, atol, rtol, mean_atol = _FIXED.unpack_from(raw, 0)
    if magic != MAGIC:
        raise GoldenFormatError(f"bad magic {magic!r}")
    if version != FORMAT_VERSION:
        raise GoldenFormatError(f"unsupported format version {version}")
    if code not in _BY_CODE:
        raise GoldenFormatError(f"unknown dtype code {code}")
    if ndim > MAX_NDIM:
        raise GoldenFormatError(f"ndim {ndim} exceeds {MAX_NDIM}")
    try:
        role_enum = Role(role)
    except ValueError as e:
        raise GoldenFormatError(f"unknown role {role}") from e
    dims_end = HEADER_FIXED_BYTES + 8 * ndim
    if len(raw) < dims_end:
        raise GoldenFormatError("file too short for the header's dims")
    shape = struct.unpack_from(f"<{ndim}Q", raw, HEADER_FIXED_BYTES)
    name, np_dtype = _BY_CODE[code]
    expected_size = dims_end + math.prod(shape) * np_dtype.itemsize
    if len(raw) != expected_size:
        raise GoldenFormatError(f"file size {len(raw)} != {expected_size} implied by header")
    data = np.frombuffer(raw, dtype=np_dtype, offset=dims_end).reshape(shape).copy()
    return GoldenTensor(
        dtype=name, role=role_enum, data=data, atol=atol, rtol=rtol, mean_atol=mean_atol
    )


def write_tensor(path: str | Path, t: GoldenTensor) -> str:
    """Write ``t`` to ``path`` (creating parent directories) and return the file's SHA-256."""
    raw = encode(t)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def read_tensor(path: str | Path) -> GoldenTensor:
    return decode(Path(path).read_bytes())


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round FP32 values to BF16 (round to nearest, ties to even) and return the raw bits."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = ((u + rounding) >> np.uint32(16)).astype(np.uint16)
    # Keep NaNs as quiet NaNs; the add above could carry a NaN payload into infinity.
    nan = np.isnan(x)
    return np.where(nan, ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), rounded)


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Widen raw BF16 bits to FP32 exactly."""
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def reference_fixture() -> dict[str, GoldenTensor]:
    """Small tensors that pin the format between Python and C++.

    Their encoded bytes are committed under ``nanoinfer/testing/tests/data/``; the C++
    reader's tests decode those files, and a pytest checks they still equal ``encode()``.
    """
    return {
        "f32_expected.bin": GoldenTensor(
            dtype="f32",
            role=Role.EXPECTED,
            data=np.array([[1.0, -2.0, 0.5], [3.25, 0.0, -0.125]], dtype=np.float32),
            atol=0.5,
            rtol=0.25,
            mean_atol=0.375,
        ),
        "bf16_param.bin": GoldenTensor(
            dtype="bf16",
            role=Role.PARAM,
            data=f32_to_bf16_bits(np.array([1.0, -2.5, 0.0, np.inf], dtype=np.float32)),
        ),
        "i32_input.bin": GoldenTensor(
            dtype="i32", role=Role.INPUT, data=np.array([0, -1, 151935], dtype=np.int32)
        ),
        "i64_input.bin": GoldenTensor(
            dtype="i64", role=Role.INPUT, data=np.array([2**40, -3], dtype=np.int64)
        ),
        "f32_scalar.bin": GoldenTensor(
            dtype="f32", role=Role.INPUT, data=np.array(3.25, dtype=np.float32)
        ),
    }


def write_reference_fixture(directory: str | Path) -> None:
    for name, t in reference_fixture().items():
        write_tensor(Path(directory) / name, t)
