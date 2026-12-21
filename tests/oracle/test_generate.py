"""Golden-file generator on tiny random Qwen2 and Qwen3 models (no download needed).

Needs the ``ml`` dependency group (torch, transformers); skipped otherwise, as in CI.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from edgeexit.oracle.generate import (  # noqa: E402
    OP_CASES,
    QK_NORM_OP_CASES,
    GoldenDirNotEmptyError,
    generate_golden,
    replace_golden,
)
from edgeexit.oracle.golden import Role, bf16_bits_to_f32, read_tensor  # noqa: E402

PROMPTS = {"p0": [5, 17, 3, 99, 42, 7, 11], "p1": [1, 2, 3, 4]}
PROVENANCE = {"model_id": "test/tiny-qwen2", "model_revision": "0" * 40}


def tiny_model(model_type="qwen2"):
    # Qwen3's heads are wider than hidden_size / heads, as in Qwen3-0.6B.
    extra = {"head_dim": 32} if model_type == "qwen3" else {}
    config = transformers.AutoConfig.for_model(
        model_type,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=40000,
        tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        **extra,
    )
    torch.manual_seed(1234)
    model = transformers.AutoModelForCausalLM.from_config(config)
    # Random biases and norm weights, so a missing bias or weight shows up in the checks.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias") or "norm" in name:
                p.copy_(torch.randn_like(p) * 0.5 + (1.0 if "norm" in name else 0.0))
    # Cast parameters only: from_pretrained(dtype=bfloat16) leaves RoPE's inv_freq in FP32.
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    return model.eval()


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    out = tmp_path_factory.mktemp("golden") / "tiny"
    generate_golden(tiny_model(), PROMPTS, out, provenance=PROVENANCE, threads=2)
    index = json.loads((out / "index.json").read_text())
    return out, index


def case(index, name):
    return next(c for c in index["cases"] if c["name"] == name)


def load(out, index, case_name, tensor_name):
    entry = next(t for t in case(index, case_name)["tensors"] if t["name"] == tensor_name)
    t = read_tensor(out / entry["file"])
    data = bf16_bits_to_f32(t.data) if t.dtype == "bf16" else t.data
    return data.astype(np.float64) if t.dtype in ("f32", "bf16") else data, t


def test_index_lists_every_op_and_prompt(golden):
    _, index = golden
    names = [c["name"] for c in index["cases"]]
    assert names == list(OP_CASES) + ["model/p0", "model/p1"]
    assert index["schema_version"] == 1
    assert index["kind"] == "golden"
    assert index["model_id"] == "test/tiny-qwen2"
    assert index["reference"]["compute_dtype"] == "float32"
    assert index["reference"]["device"] == "cpu"
    assert index["reference"]["torch_num_threads"] == 2
    assert {"torch", "transformers", "numpy", "python"} <= set(index["libraries"])
    assert index["config"]["hidden_size"] == 64
    assert index["config"]["head_dim"] == 16  # derived when config.json omits it


def test_every_listed_file_exists_and_matches_its_entry(golden):
    out, index = golden
    listed = set()
    for c in index["cases"]:
        for entry in c["tensors"]:
            path = out / entry["file"]
            listed.add(entry["file"])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
            t = read_tensor(path)
            assert t.dtype == entry["dtype"]
            assert list(t.data.shape) == entry["shape"]
            assert t.role.name.lower() == entry["role"]
            assert (t.atol, t.rtol, t.mean_atol) == (
                entry["atol"],
                entry["rtol"],
                entry["mean_atol"],
            )
    on_disk = {str(p.relative_to(out)) for p in out.rglob("*.bin")}
    assert on_disk == listed


def test_generation_is_bitwise_deterministic(golden, tmp_path):
    out, _ = golden
    again = tmp_path / "again"
    generate_golden(tiny_model(), PROMPTS, again, provenance=PROVENANCE, threads=2)
    files = sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(again) for p in again.rglob("*") if p.is_file())
    for rel in files:
        assert (out / rel).read_bytes() == (again / rel).read_bytes(), rel


def test_params_are_exact_bf16_copies_of_the_model_weights(golden):
    out, index = golden
    model = tiny_model()
    state = model.state_dict()
    for name in ["model.embed_tokens.weight", "model.layers.0.input_layernorm.weight"]:
        t = read_tensor(out / "params" / f"{name}.bin")
        assert t.role is Role.PARAM and t.dtype == "bf16"
        want = state[name].view(torch.int16).numpy().view(np.uint16)
        np.testing.assert_array_equal(t.data, want)


def test_embedding_is_an_exact_row_gather(golden):
    out, index = golden
    ids, _ = load(out, index, "embedding", "ids")
    table, _ = load(out, index, "embedding", "weight")
    y, t = load(out, index, "embedding", "y")
    np.testing.assert_array_equal(y, table[ids])
    assert (t.atol, t.rtol, t.mean_atol) == (0.0, 0.0, 0.0)


def test_rmsnorm_matches_formula(golden):
    out, index = golden
    x, _ = load(out, index, "rmsnorm", "x")
    w, _ = load(out, index, "rmsnorm", "weight")
    y, t = load(out, index, "rmsnorm", "y")
    eps = case(index, "rmsnorm")["attrs"]["eps"]
    want = w * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    np.testing.assert_allclose(y, want, rtol=1e-5, atol=1e-5)
    assert t.atol > 0


def rope_numpy(x, positions, theta):
    half = x.shape[-1] // 2
    inv_freq = 1.0 / theta ** (np.arange(0, 2 * half, 2) / (2 * half))
    ang = positions[:, None].astype(np.float64) * inv_freq[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, -1)[:, None, :]
    sin = np.concatenate([np.sin(ang)] * 2, -1)[:, None, :]
    rot = np.concatenate([-x[..., half:], x[..., :half]], -1)
    return x * cos + rot * sin


@pytest.mark.parametrize("name", ["rope", "rope_long"])
def test_rope_matches_formula(golden, name):
    out, index = golden
    theta = case(index, name)["attrs"]["theta"]
    pos, _ = load(out, index, name, "positions")
    for x_name, y_name in [("q", "q_out"), ("k", "k_out")]:
        x, _ = load(out, index, name, x_name)
        y, _ = load(out, index, name, y_name)
        # FP32 angles lose precision at large positions, so compare loosely; the kernel test
        # uses the stored expected values, not this formula.
        tol = 1e-4 if name == "rope" else 2e-2
        np.testing.assert_allclose(y, rope_numpy(x, pos, theta), rtol=tol, atol=tol)
    if name == "rope_long":
        assert pos.min() >= 32000


def attention_numpy(q, k, v, q_positions, scale):
    group = q.shape[1] // k.shape[1]
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    scores = np.einsum("qhd,khd->hqk", q, k) * scale
    mask = np.arange(k.shape[0])[None, :] > q_positions[:, None]
    scores = np.where(mask[None], -np.inf, scores)
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", p, v)


@pytest.mark.parametrize("name", ["attention_prefill", "attention_decode"])
def test_attention_matches_formula(golden, name):
    out, index = golden
    q, _ = load(out, index, name, "q")
    k, _ = load(out, index, name, "k")
    v, _ = load(out, index, name, "v")
    qpos, _ = load(out, index, name, "q_positions")
    o, _ = load(out, index, name, "o")
    scale = case(index, name)["attrs"]["scale"]
    np.testing.assert_allclose(o, attention_numpy(q, k, v, qpos, scale), rtol=1e-4, atol=1e-5)
    if name == "attention_decode":
        assert q.shape[0] == 1 and qpos.tolist() == [k.shape[0] - 1]


def test_mlp_matches_formula(golden):
    out, index = golden
    x, _ = load(out, index, "mlp", "x")
    g, _ = load(out, index, "mlp", "gate_proj")
    u, _ = load(out, index, "mlp", "up_proj")
    d, _ = load(out, index, "mlp", "down_proj")
    y, _ = load(out, index, "mlp", "y")
    a = x @ g.T
    want = ((a / (1 + np.exp(-a))) * (x @ u.T)) @ d.T
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-4)


def test_lm_head_and_softmax_entropy_match_formulas(golden):
    out, index = golden
    h, _ = load(out, index, "lm_head", "h")
    w, _ = load(out, index, "lm_head", "weight")
    logits, _ = load(out, index, "lm_head", "logits")
    np.testing.assert_allclose(logits, h @ w.T, rtol=1e-4, atol=1e-4)

    z, _ = load(out, index, "softmax_entropy", "logits")
    lse, _ = load(out, index, "softmax_entropy", "logsumexp")
    ent, _ = load(out, index, "softmax_entropy", "entropy")
    m = z.max(-1, keepdims=True)
    want_lse = (m + np.log(np.exp(z - m).sum(-1, keepdims=True)))[:, 0]
    p = np.exp(z - want_lse[:, None])
    np.testing.assert_allclose(lse, want_lse, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ent, -(p * np.log(p)).sum(-1), rtol=1e-5, atol=1e-6)
    # Rows cover peaked and flat distributions, not just the model's own logits.
    assert ent.max() - ent.min() > 1.0


def test_residual_add_is_a_plain_sum(golden):
    out, index = golden
    h, _ = load(out, index, "residual_add", "residual")
    x, _ = load(out, index, "residual_add", "x")
    y, t = load(out, index, "residual_add", "y")
    np.testing.assert_allclose(y, h + x, rtol=1e-6, atol=1e-6)
    assert t.atol > 0


def test_q_proj_adds_the_bias(golden):
    out, index = golden
    x, _ = load(out, index, "q_proj", "x")
    w, _ = load(out, index, "q_proj", "weight")
    b, _ = load(out, index, "q_proj", "bias")
    y, t = load(out, index, "q_proj", "y")
    assert np.abs(b).max() > 0
    np.testing.assert_allclose(y, x @ w.T + b, rtol=1e-4, atol=1e-4)
    assert t.atol > 0


@pytest.fixture(scope="module")
def qwen3_golden(tmp_path_factory):
    out = tmp_path_factory.mktemp("golden") / "tiny-qwen3"
    index = generate_golden(tiny_model("qwen3"), PROMPTS, out, provenance=PROVENANCE, threads=2)
    return out, index


def test_a_qwen3_set_adds_qk_norm_and_has_no_bias(qwen3_golden):
    out, index = qwen3_golden
    names = [c["name"] for c in index["cases"]]
    assert names == [*OP_CASES, *QK_NORM_OP_CASES, "model/p0", "model/p1"]
    assert index["config"]["model_type"] == "qwen3" and index["config"]["head_dim"] == 32
    assert [t["name"] for t in case(index, "q_proj")["tensors"]] == ["x", "weight", "y"]

    x, _ = load(out, index, "q_norm", "x")
    w, _ = load(out, index, "q_norm", "weight")
    y, t = load(out, index, "q_norm", "y")
    assert x.shape == (3 * 4, 32) and w.shape == (32,)  # One row per head.
    eps = case(index, "q_norm")["attrs"]["eps"]
    want = w * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    np.testing.assert_allclose(y, want, rtol=1e-5, atol=1e-5)
    assert t.atol > 0


def test_a_qwen3_model_case_matches_a_direct_fp32_forward(qwen3_golden):
    out, index = qwen3_golden
    ids, _ = load(out, index, "model/p0", "ids")
    logits, _ = load(out, index, "model/p0", "logits")
    model = tiny_model("qwen3").float()
    with torch.no_grad():
        ref = model(input_ids=torch.tensor(ids[None].astype(np.int64))).logits[0].double()
    np.testing.assert_allclose(logits, ref.numpy(), rtol=1e-5, atol=1e-5)


def test_refuses_an_architecture_it_has_no_reference_for(tmp_path):
    config = transformers.LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    model = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    with pytest.raises(NotImplementedError, match="llama"):
        generate_golden(model, PROMPTS, tmp_path / "x", provenance=PROVENANCE, threads=2)


def test_softmax_entropy_reference_is_computed_in_fp64(golden):
    # Over a real vocabulary, plain FP32 sums drift by several ulps, more than the tolerance.
    out, index = golden
    z = load(out, index, "softmax_entropy", "logits")[0].astype(np.float64)
    m = z.max(-1, keepdims=True)
    w = np.exp(z - m)
    s = w.sum(-1)
    lse, _ = load(out, index, "softmax_entropy", "logsumexp")
    ent, _ = load(out, index, "softmax_entropy", "entropy")
    assert case(index, "softmax_entropy")["attrs"]["reference_dtype"] == "float64"
    half_ulp = 2.0**-24  # The stored values are FP64 results rounded once, to FP32.
    np.testing.assert_allclose(lse, m[:, 0] + np.log(s), rtol=half_ulp, atol=1e-12)
    want_ent = np.log(s) - (w * (z - m)).sum(-1) / s
    np.testing.assert_allclose(ent, want_ent, rtol=half_ulp, atol=1e-12)


def test_model_case_matches_a_direct_fp32_forward(golden):
    out, index = golden
    ids, _ = load(out, index, "model/p0", "ids")
    logits, lt = load(out, index, "model/p0", "logits")
    hidden, ht = load(out, index, "model/p0", "hidden")
    model = tiny_model().float()
    with torch.no_grad():
        ref = model(input_ids=torch.tensor(ids[None].astype(np.int64))).logits[0].double()
    np.testing.assert_allclose(logits, ref.numpy(), rtol=1e-5, atol=1e-5)
    assert logits.shape == (len(PROMPTS["p0"]), 128)
    assert hidden.shape == (len(PROMPTS["p0"]), 64)
    assert lt.atol > 0 and ht.atol > 0


def test_tolerances_come_from_measured_low_precision_error(golden):
    _, index = golden
    safety = index["reference"]["tolerance_safety"]
    for c in index["cases"]:
        for entry in c["tensors"]:
            if entry["role"] != "expected" or c["tolerance_basis"] == "exact":
                continue  # Exact outputs (sampled tokens) are checked in their own test.
            max_err, mean_err = entry["lowp_max_abs_err"], entry["lowp_mean_abs_err"]
            assert 0 <= mean_err <= max_err
            if c["tolerance_basis"] == "fp32-reorder":
                # Never tighter than one FP32 ulp of the largest value: summation order alone
                # can move the result that far, even when this machine's two orders agree.
                floor = entry["atol_floor"]
                assert floor > 0
                assert entry["atol"] == pytest.approx(safety * max(max_err, floor))
                assert entry["mean_atol"] == pytest.approx(safety * max(mean_err, floor))
            else:
                assert entry["atol"] == pytest.approx(safety * max_err)
                assert entry["mean_atol"] == pytest.approx(safety * mean_err)
            assert entry["rtol"] == 0.0


def test_mean_bound_is_much_tighter_than_the_max_bound_for_the_model(golden):
    _, index = golden
    logits = next(t for t in case(index, "model/p0")["tensors"] if t["name"] == "logits")
    assert 0 < logits["mean_atol"] < logits["atol"]


def test_refuses_a_non_empty_output_directory(tmp_path):
    (tmp_path / "old.bin").write_bytes(b"x")
    with pytest.raises(GoldenDirNotEmptyError):
        generate_golden(tiny_model(), PROMPTS, tmp_path, provenance=PROVENANCE, threads=2)
    assert (tmp_path / "old.bin").read_bytes() == b"x"


def test_default_output_dir_is_one_directory_per_model_under_the_repo():
    from edgeexit.oracle.generate import default_output_dir

    repo = Path(__file__).resolve().parents[2]
    assert default_output_dir("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B") == (
        repo / "data" / "golden" / "deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B"
    )


def test_replace_swaps_in_a_fresh_set_and_leaves_nothing_behind(golden, tmp_path):
    src, _ = golden
    out = tmp_path / "set"
    out.mkdir()
    (out / "stale.bin").write_bytes(b"old")
    replace_golden(tiny_model(), PROMPTS, out, provenance=PROVENANCE, threads=2)
    assert not (out / "stale.bin").exists()
    assert (out / "index.json").read_bytes() == (src / "index.json").read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["set"]


def test_replace_keeps_the_old_set_when_generation_fails(tmp_path):
    out = tmp_path / "set"
    out.mkdir()
    (out / "stale.bin").write_bytes(b"old")
    with pytest.raises(ValueError, match="provenance"):
        replace_golden(tiny_model(), PROMPTS, out, provenance={}, threads=2)
    assert (out / "stale.bin").read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["set"]


def test_sample_case_is_the_reference_sampler_on_its_own_inputs(golden):
    from edgeexit.oracle.generate import SAMPLE_MARGIN
    from edgeexit.oracle.sampling import SamplingParams, nucleus_margin, philox_words, sample

    out, index = golden
    get = {
        t["name"]: load(out, index, "sample", t["name"]) for t in case(index, "sample")["tensors"]
    }
    z = get["logits"][0].astype(np.float32)
    temperature, top_p = (
        get["temperature"][0].astype(np.float32),
        get["top_p"][0].astype(np.float32),
    )
    top_k = get["top_k"][0]
    as_u64 = {
        k: get[k][0].astype(np.int64).view(np.uint64)
        for k in ("seed", "query_id", "branch_id", "position")
    }
    for name in ("philox", "token", "kept"):
        t = get[name][1]
        assert (t.role, t.atol, t.mean_atol) == (Role.EXPECTED, 0.0, 0.0)
    assert case(index, "sample")["tolerance_basis"] == "exact"
    assert get["branch_id"][0].astype(np.int64).view(np.uint64).max() >= 1 << 63  # A side branch.
    assert {float(t) for t in temperature} >= {0.0, float(np.float32(0.6))}
    for r in range(len(z)):
        key = {k: int(v[r]) for k, v in as_u64.items()}
        params = SamplingParams(float(temperature[r]), float(top_p[r]), int(top_k[r]))
        s = sample(torch.from_numpy(z[r]), params, **key)
        assert get["token"][0][r] == s.token
        assert get["kept"][0][r] == s.kept
        assert list(get["philox"][0][r]) == list(philox_words(**key))
        assert s.margin >= SAMPLE_MARGIN  # Clear of a CDF boundary and of the nucleus edge.
        assert nucleus_margin(torch.from_numpy(z[r]), params) >= SAMPLE_MARGIN


def test_logit_hash_case_is_the_reference_hash_of_its_rows(golden):
    from edgeexit.oracle.logit_hash import logit_hash

    out, index = golden
    z = load(out, index, "logit_hash", "logits")[0].astype(np.float32)
    h, meta = load(out, index, "logit_hash", "hash")
    assert (meta.role, meta.atol, meta.mean_atol) == (Role.EXPECTED, 0.0, 0.0)
    assert case(index, "logit_hash")["tolerance_basis"] == "exact"
    assert np.isnan(z).any() and np.isinf(z).any()
    hashes = h.astype(np.int64).view(np.uint64)
    assert [int(x) for x in hashes] == [logit_hash(r) for r in z]
    assert len(set(hashes.tolist())) == len(z)
