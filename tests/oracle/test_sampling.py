"""The sampler reference: Philox-4x32-10, the key layout, and sampling (docs/SPEC.md §4.3)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from edgeexit.oracle.sampling import (  # noqa: E402
    MASK32,
    SamplingParams,
    kept_tokens,
    nucleus_margin,
    philox4x32_10,
    sample,
    side_branch_id,
    uniform,
)

# Known-answer vectors of Philox-4x32-10, checked against cuRAND's curand_Philox4x32_10.
KAT = [
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((MASK32,) * 4, (MASK32, MASK32), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
]


@pytest.mark.parametrize(("counter", "key", "want"), KAT)
def test_philox_matches_the_known_answers(counter, key, want):
    assert philox4x32_10(counter, key) == want


def test_the_key_and_counter_follow_the_spec_layout():
    # Key = the seed, low word first; counter = (query_id, position, branch_id low, high).
    seed, query, position, branch = 0x299F31D0A4093822, 0x243F6A88, 0x85A308D3, 0x037073441319_8A2E
    want = philox4x32_10(
        (query, position, branch & MASK32, branch >> 32), (seed & MASK32, seed >> 32)
    )
    assert uniform(seed, query, branch, position) == (want[0] >> 8) / 2**24


def test_a_side_branch_id_packs_its_fields_and_refuses_overflow():
    assert side_branch_id(kind=2, variant=3, replica=5, fork_pos=1000) == (
        1 << 63 | 2 << 56 | 3 << 48 | 5 << 32 | 1000
    )
    assert side_branch_id(kind=127, variant=255, replica=65535, fork_pos=MASK32) == 2**64 - 1
    for bad in ({"kind": 128}, {"variant": 256}, {"replica": 1 << 16}, {"fork_pos": 1 << 32}):
        with pytest.raises(ValueError):
            side_branch_id(**{"kind": 1, "variant": 0, "replica": 0, "fork_pos": 0, **bad})


def logits_row(seed=0, vocab=1000, scale=3.0):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal(vocab, np.float32) * scale)


def test_greedy_takes_the_first_largest_logit():
    z = logits_row()
    z[[10, 20]] = z.max() + 1
    r = sample(z, SamplingParams(temperature=0.0), seed=1, query_id=2, branch_id=0, position=3)
    assert (r.token, r.kept) == (10, 1)


def test_top_k_and_top_p_keep_what_hf_keeps():
    z = logits_row()
    for params in [
        SamplingParams(0.6, 0.95, 0),
        SamplingParams(0.6, 0.95, 20),
        SamplingParams(1.0, 1.0, 1),
        SamplingParams(1.3, 0.5, 50),
    ]:
        kept = kept_tokens(z, params)
        scaled = z / params.temperature
        if params.top_k:
            assert int(kept.sum()) <= params.top_k
        p = torch.softmax(scaled, -1).double()
        # The kept tokens are the most likely ones, and hold at least top_p of the top-k mass.
        assert p[kept].min() > p[~kept].max()
        top = p[scaled >= torch.topk(scaled, params.top_k or len(z)).values[-1]]
        assert p[kept].sum() >= params.top_p * top.sum() - 1e-6


def test_sampling_inverts_the_cdf_of_the_kept_tokens_in_id_order():
    z = logits_row(scale=1.0)
    params = SamplingParams(1.0, 0.9, 0)
    kept = kept_tokens(z, params)
    p = torch.where(kept, torch.softmax(z.double(), -1), 0.0)
    cdf = (p / p.sum()).cumsum(0)
    for position in range(20):
        r = sample(z, params, seed=7, query_id=1, branch_id=0, position=position)
        u = uniform(7, 1, 0, position)
        assert r.u == u
        assert r.token == int(
            torch.searchsorted(cdf, torch.tensor(u, dtype=torch.float64), right=True)
        )
        assert kept[r.token]
        assert r.margin == pytest.approx(float((cdf[kept] - u).abs().min()), abs=1e-12)
        assert r.kept == int(kept.sum())


def test_draws_depend_on_every_part_of_the_key():
    base = uniform(1, 2, 3, 4)
    assert (
        len(
            {
                base,
                uniform(2, 2, 3, 4),
                uniform(1, 3, 3, 4),
                uniform(1, 2, 4, 4),
                uniform(1, 2, 3, 5),
            }
        )
        == 5
    )


def test_the_nucleus_margin_is_the_distance_to_changing_the_kept_set():
    z = logits_row(scale=1.0)
    params = SamplingParams(1.0, 0.9, 0)
    m = nucleus_margin(z, params)
    assert 0 < m < 0.01
    kept = kept_tokens(z, params)
    for nudge in (-0.9 * m, 0.9 * m):
        assert torch.equal(kept_tokens(z, SamplingParams(1.0, 0.9 + nudge, 0)), kept)
    p = torch.softmax(z.double(), -1)
    mass = float(p[kept].sum())
    near = 0.9 + m * 1.01 if mass - 0.9 == m else 0.9 - m * 1.01
    assert not torch.equal(kept_tokens(z, SamplingParams(1.0, near, 0)), kept)
    assert nucleus_margin(z, SamplingParams(1.0, 1.0, 0)) == float("inf")
    tie = z.clone()
    order = torch.argsort(p, descending=True)
    last = int(kept.sum()) - 1
    tie[order[last + 1]] = tie[order[last]]
    assert nucleus_margin(tie, params) == 0.0
