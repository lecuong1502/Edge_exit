"""Argument checks of python -m edgeexit.runspec (no network)."""

import pytest

from edgeexit.runspec.__main__ import main


@pytest.mark.parametrize(
    "argv",
    [
        ["build"],
        ["build", "--model", "qwen3-1.7b"],
        ["build", "--benchmark", "math500"],
        ["build", "--all", "--model", "qwen3-1.7b"],
        ["build", "--model", "gpt-2", "--benchmark", "math500"],
    ],
)
def test_bad_build_arguments_exit_with_usage(argv, capsys):
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
    assert "usage" in capsys.readouterr().err


def test_build_refuses_a_pair_outside_the_model_matrix(capsys):
    with pytest.raises(SystemExit) as e:
        main(["build", "--model", "nemotron-nano-4b", "--benchmark", "gsm8k"])
    assert e.value.code == 2
    assert "ADR-0007" in capsys.readouterr().err
