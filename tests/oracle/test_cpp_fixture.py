"""The committed C++ fixture must equal what the Python writer produces today."""

from pathlib import Path

import pytest

from edgeexit.oracle.golden import encode, reference_fixture

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "nanoinfer" / "testing" / "tests" / "data"
REGENERATE = (
    'uv run python -c "from edgeexit.oracle.golden import write_reference_fixture; '
    "write_reference_fixture('nanoinfer/testing/tests/data')\""
)


@pytest.mark.parametrize("name", sorted(reference_fixture()))
def test_committed_fixture_matches_writer(name):
    path = FIXTURE_DIR / name
    assert path.exists(), f"missing {path}; regenerate with: {REGENERATE}"
    assert path.read_bytes() == encode(reference_fixture()[name]), (
        f"{name} differs from the writer's output; if the format changed on purpose, "
        f"bump FORMAT_VERSION and regenerate with: {REGENERATE}"
    )
