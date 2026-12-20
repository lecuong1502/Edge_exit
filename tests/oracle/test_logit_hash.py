import numpy as np

from edgeexit.oracle.logit_hash import logit_hash, mix64


def test_mix64_is_splitmix64s_finalizer():
    # SplitMix64 with state 0: the first output is mix64(0x9E3779B97F4A7C15).
    assert int(mix64(np.uint64(0x9E3779B97F4A7C15))) == 0xE220A8397B1DCDAF
    assert int(mix64(np.uint64(0))) == 0


def test_any_changed_bit_changes_the_hash():
    rng = np.random.default_rng(0)
    z = rng.standard_normal(151936).astype(np.float32)
    base = logit_hash(z)
    for i in (0, 77777, z.size - 1):
        for bit in (0, 22, 31):
            w = z.copy()
            w.view(np.uint32)[i] ^= np.uint32(1 << bit)
            assert logit_hash(w) != base
    swapped = z.copy()
    swapped[[1, 2]] = swapped[[2, 1]]
    assert logit_hash(swapped) != base
    assert logit_hash(z[:-1]) != base
    assert logit_hash(np.zeros(4, np.float32)) != logit_hash(np.array([0, -0.0, 0, 0], np.float32))


def test_a_one_logit_row_by_hand():
    bits = int(np.float32(1.5).view(np.uint32))
    term = int(mix64(np.uint64(bits)))  # Index 0.
    assert logit_hash(np.array([1.5], np.float32)) == int(mix64(np.uint64((term + 1) % 2**64)))
