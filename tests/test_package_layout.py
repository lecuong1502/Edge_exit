import importlib

import pytest

import edgeexit

# Offline-tier subpackages defined in docs/SPEC.md §3.
SUBPACKAGES = ["runspec", "quant", "oracle", "probes", "fidelity", "eval", "analysis"]


def test_version_matches_project_metadata():
    from importlib.metadata import version

    assert edgeexit.__version__ == version("edgeexit")


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_is_importable_and_documented(name):
    module = importlib.import_module(f"edgeexit.{name}")
    assert module.__doc__, f"edgeexit.{name} needs a module docstring stating its role"
