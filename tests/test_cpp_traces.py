"""The traces manifest the C++ engine writes must be one edgeexit.manifest reads (SPEC §6.1)."""

from pathlib import Path

from edgeexit.manifest import read_manifest

# Written by nanoinfer::io::manifest_json() exactly (nanoinfer/tests/trace_test.cpp).
FIXTURE = Path(__file__).resolve().parents[1] / "nanoinfer" / "tests" / "data" / "traces"


def test_reads_the_manifest_the_cpp_writer_writes():
    manifest = read_manifest(
        FIXTURE, kind="traces", expect={"model_revision": "abc123", "seeds": [7]}
    )
    assert sorted(manifest["files"]) == ["logit_hashes.jsonl", "traces.jsonl"]
    assert manifest["sampling"]["max_new_tokens"] == 64
    assert manifest["inputs"][0]["kind"] == "runspec"
