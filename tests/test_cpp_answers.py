"""The answers manifest the C++ engine writes must be one edgeexit.manifest reads (SPEC §6.1)."""

from pathlib import Path

from edgeexit.manifest import read_manifest

# Written by nanoinfer::io::answers_manifest_json() exactly (nanoinfer/tests/trace_test.cpp).
FIXTURE = Path(__file__).resolve().parents[1] / "nanoinfer" / "tests" / "data" / "answers"


def test_reads_the_manifest_the_cpp_writer_writes():
    manifest = read_manifest(FIXTURE, kind="answers", expect={"seeds": [7]})
    assert sorted(manifest["files"]) == ["answers.jsonl"]
    assert manifest["sampling"]["max_new_tokens"] == 512
