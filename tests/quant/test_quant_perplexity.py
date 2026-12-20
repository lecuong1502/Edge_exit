"""Perplexity over token windows (issue #15)."""

import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from edgeexit.quant import perplexity as ppl  # noqa: E402


def tiny_model():
    config = transformers.Qwen2Config(
        vocab_size=300,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    torch.manual_seed(0)
    return transformers.Qwen2ForCausalLM(config).float().eval()


def test_perplexity_is_exp_of_the_mean_nll_of_each_window_scored_alone(monkeypatch):
    monkeypatch.setattr(ppl, "LOGIT_CHUNK", 3)  # several LM-head calls per window
    model = tiny_model()
    g = torch.Generator().manual_seed(1)
    windows = [torch.randint(0, 300, (10,), generator=g).tolist() for _ in range(3)]
    got = ppl.perplexity(model, windows)
    nll, n = 0.0, 0
    with torch.no_grad():
        for w in windows:
            ids = torch.tensor([w])
            loss = model(ids, labels=ids).loss.item()  # mean over the 9 predicted tokens
            nll, n = nll + loss * 9, n + 9
    assert got["tokens"] == 27 and got["windows"] == 3
    assert got["mean_nll"] == pytest.approx(nll / n, rel=1e-5)
    assert got["perplexity"] == pytest.approx(math.exp(nll / n), rel=1e-5)


def test_perplexity_refuses_no_windows():
    with pytest.raises(ValueError, match="no windows"):
        ppl.perplexity(tiny_model(), [])
