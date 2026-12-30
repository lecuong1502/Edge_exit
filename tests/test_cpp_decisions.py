"""The files edgeexit-replay reads and writes must be ones edgeexit.manifest reads (SPEC §6.5)."""

import json
from pathlib import Path

from edgeexit.manifest import MANIFEST_NAME, file_sha256, read_manifest

# Read and written by edgeexit-replay exactly (nanoinfer/tests/replay_test.cpp).
DATA = Path(__file__).resolve().parents[1] / "nanoinfer" / "tests" / "data"


def test_reads_the_signals_manifest_the_replay_test_uses():
    manifest = read_manifest(DATA / "signals", kind="signals")
    assert manifest["extractors"] == ["dynasor@1", "eat@1", "rom@1"]


def test_reads_the_manifest_the_cpp_writer_writes():
    manifest = read_manifest(DATA / "decisions", kind="decisions", expect={"seeds": [7]})
    assert manifest["inputs"][0]["manifest_sha256"] == file_sha256(DATA / "signals" / MANIFEST_NAME)


def test_every_decision_names_a_config():
    def records(name):
        return [json.loads(x) for x in (DATA / "decisions" / name).read_text().splitlines()]

    rules = {c["config"]: c["rule"] for c in records("configs.jsonl")}
    decisions = records("decisions.jsonl")
    assert {d["config"] for d in decisions} == set(rules)
    assert all(d["rule"] == rules[d["config"]] for d in decisions)
