"""configs/quant.yaml (docs/SPEC.md §4.2, issue #15)."""

import pytest

from edgeexit.quant.config import load_quant_config
from edgeexit.runspec.config import ConfigError


def test_the_committed_config_has_every_precision_of_the_matrix():
    cfg = load_quant_config()
    assert sorted(cfg.precisions) == ["fp8", "w3", "w4-awq", "w4-gptq"]
    awq, gptq, w3 = cfg.precision("w4-awq"), cfg.precision("w4-gptq"), cfg.precision("w3")
    assert (awq.method, awq.num_bits, awq.symmetric, awq.group_size) == ("awq", 4, False, 128)
    assert awq.calibration_seq_len == 512 and gptq.calibration_seq_len is None
    assert cfg.calibration.seq_len == 2048
    assert (gptq.method, gptq.num_bits, gptq.symmetric, gptq.group_size) == ("gptq", 4, True, 128)
    assert (w3.method, w3.num_bits, w3.symmetric, w3.group_size) == ("gptq", 3, True, 128)
    assert not cfg.precision("fp8").needs_calibration and awq.needs_calibration
    assert cfg.ignore == ["lm_head"]
    assert [s.name for s in cfg.perplexity_sources] == ["wikitext2", "reasoning"]
    with pytest.raises(ConfigError, match="w2"):
        cfg.precision("w2")


def test_refuses_an_unpinned_source_and_an_unknown_method(tmp_path):
    text = (load_quant_config.__defaults__[0]).read_text()
    bad = tmp_path / "quant.yaml"
    bad.write_text(text.replace("1588ec454efa1a09f29cd18ddd04fe05fc8653a2", "main"))
    with pytest.raises(ConfigError, match="calibration.revision"):
        load_quant_config(bad)
    bad.write_text(text.replace("method: awq", "method: hqq"))
    with pytest.raises(ConfigError, match="hqq"):
        load_quant_config(bad)
