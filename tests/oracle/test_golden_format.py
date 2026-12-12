"""Golden tensor file format (docs/SPEC.md §6.8): one binary file per tensor."""

import struct

import numpy as np
import pytest

from edgeexit.oracle.golden import (
    HEADER_FIXED_BYTES,
    MAGIC,
    GoldenFormatError,
    GoldenTensor,
    Role,
    bf16_bits_to_f32,
    decode,
    encode,
    f32_to_bf16_bits,
    read_tensor,
    write_tensor,
)


def test_header_layout_is_fixed_little_endian():
    t = GoldenTensor(
        dtype="f32",
        role=Role.EXPECTED,
        data=np.arange(6, dtype=np.float32).reshape(2, 3),
        atol=0.5,
        rtol=0.25,
        mean_atol=0.125,
    )
    raw = encode(t)

    assert raw[:4] == MAGIC == b"EEGT"
    version, dtype_code, ndim, role, reserved = struct.unpack_from("<5I", raw, 4)
    assert (version, dtype_code, ndim, role, reserved) == (1, 1, 2, 2, 0)
    assert struct.unpack_from("<3d", raw, 24) == (0.5, 0.25, 0.125)
    assert HEADER_FIXED_BYTES == 48
    assert struct.unpack_from("<2Q", raw, HEADER_FIXED_BYTES) == (2, 3)
    payload = raw[HEADER_FIXED_BYTES + 16 :]
    assert payload == np.arange(6, dtype="<f4").tobytes()
    assert len(raw) == 48 + 8 * 2 + 6 * 4


@pytest.mark.parametrize(
    ("dtype", "array"),
    [
        ("f32", np.array([1.5, -2.0, np.inf], dtype=np.float32)),
        ("bf16", np.array([[0x3F80, 0xC000], [0x7F80, 0x0001]], dtype=np.uint16)),
        ("i32", np.array([0, -1, 151935], dtype=np.int32)),
        ("i64", np.array([2**40, -3], dtype=np.int64)),
        ("f32", np.array(3.25, dtype=np.float32)),  # 0-d scalar
    ],
)
def test_round_trip_preserves_bits_shape_and_role(dtype, array):
    t = GoldenTensor(dtype=dtype, role=Role.INPUT, data=array)
    back = decode(encode(t))
    assert back.dtype == dtype
    assert back.role is Role.INPUT
    assert back.data.shape == array.shape
    assert back.data.tobytes() == array.tobytes()


def test_write_then_read_file_returns_sha256(tmp_path):
    t = GoldenTensor(dtype="i32", role=Role.INPUT, data=np.array([7, 8], dtype=np.int32))
    path = tmp_path / "sub" / "ids.bin"
    digest = write_tensor(path, t)

    import hashlib

    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert read_tensor(path).data.tolist() == [7, 8]


def test_only_expected_outputs_carry_tolerances():
    with pytest.raises(ValueError, match="tolerance"):
        GoldenTensor(dtype="f32", role=Role.INPUT, data=np.zeros(2, dtype=np.float32), atol=1e-3)


@pytest.mark.parametrize("which", ["atol", "rtol", "mean_atol"])
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_tolerances_must_be_finite_and_non_negative(which, bad):
    with pytest.raises(ValueError, match="tolerance"):
        GoldenTensor(dtype="f32", role=Role.EXPECTED, data=np.zeros(1, np.float32), **{which: bad})


def test_round_trip_keeps_all_three_tolerances():
    t = GoldenTensor(
        dtype="f32", role=Role.EXPECTED, data=np.ones(2, np.float32), atol=3, rtol=0.5, mean_atol=1
    )
    back = decode(encode(t))
    assert (back.atol, back.rtol, back.mean_atol) == (3.0, 0.5, 1.0)


def test_array_dtype_must_match_declared_dtype():
    with pytest.raises(ValueError, match="dtype"):
        GoldenTensor(dtype="bf16", role=Role.INPUT, data=np.zeros(2, dtype=np.float32))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda b: b"XXXX" + b[4:], "magic"),
        (lambda b: b[:4] + struct.pack("<I", 2) + b[8:], "version"),
        (lambda b: b[:8] + struct.pack("<I", 99) + b[12:], "dtype"),
        (lambda b: b[:-1], "size"),
        (lambda b: b + b"\x00", "size"),
        (lambda b: b[:10], "header"),
    ],
)
def test_decode_rejects_corrupt_files(mutate, message):
    good = encode(GoldenTensor(dtype="f32", role=Role.INPUT, data=np.ones(3, np.float32)))
    with pytest.raises(GoldenFormatError, match=message):
        decode(mutate(good))


def test_bf16_conversion_rounds_to_nearest_even_and_round_trips():
    x = np.array([1.0, -2.5, 1.0 + 2**-8, 1.0 + 3 * 2**-8, 0.0, -0.0], dtype=np.float32)
    bits = f32_to_bf16_bits(x)
    # 1 + 2^-8 is a tie between 1.0 and 1 + 2^-7: rounds to even (1.0).
    # 1 + 3*2^-8 is a tie between 1 + 2^-7 and 1 + 2^-6: rounds to even (1 + 2^-6).
    assert bits.dtype == np.uint16
    assert bits.tolist() == [0x3F80, 0xC020, 0x3F80, 0x3F82, 0x0000, 0x8000]
    assert bf16_bits_to_f32(bits).tolist() == [1.0, -2.5, 1.0, 1.0 + 2**-6, 0.0, -0.0]
    np.testing.assert_array_equal(f32_to_bf16_bits(bf16_bits_to_f32(bits)), bits)


def test_bf16_conversion_keeps_nan_a_nan():
    bits = f32_to_bf16_bits(np.array([np.nan], dtype=np.float32))
    assert np.isnan(bf16_bits_to_f32(bits)[0])
