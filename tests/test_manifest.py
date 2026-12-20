"""Manifest schema v1 (docs/SPEC.md §6.1, ADR-0005)."""

import hashlib
import json

import pytest

from edgeexit.manifest import (
    KINDS,
    SCHEMA_VERSION,
    ManifestError,
    new_manifest,
    read_manifest,
    write_manifest,
)


def runspec_manifest(**overrides):
    fields = {
        "model_id": "org/model",
        "model_revision": "a" * 40,
        "benchmark": "math500",
        "split": "test",
        "sources": [{"name": "math500", "repo": "org/data", "revision": "b" * 40}],
        "libraries": {"transformers": "5.0"},
    }
    fields.update(overrides)
    return new_manifest("runspec", **fields)


def write_payload(directory, name="queries.jsonl", content=b'{"query_id": 0}\n'):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_bytes(content)
    return name


def test_round_trip_records_schema_and_file_hashes(tmp_path):
    name = write_payload(tmp_path)
    write_manifest(tmp_path, runspec_manifest(), files=[name])
    m = read_manifest(tmp_path, kind="runspec")
    assert m["schema_version"] == SCHEMA_VERSION == 1
    assert m["kind"] == "runspec"
    assert m["files"] == {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()}
    assert m["inputs"] == []
    assert m["nanoinfer_commit"]  # repo commit, possibly with a -dirty suffix
    assert m["created_at"].endswith("Z")


def test_kinds_match_the_spec():
    assert KINDS == (
        "runspec",
        "quantized_model",
        "traces",
        "signals",
        "answers",
        "decisions",
        "measurements",
    )


def test_a_quantized_model_manifest_records_how_it_was_quantized(tmp_path):
    fields = {
        "model_id": "org/model",
        "model_revision": "a" * 40,
        "precision": "w4-gptq",
        "lm_head_dtype": "bf16",
        "checkpoint_sha256": {"model.safetensors": "c" * 64},
        "quantization": {"tool": "llmcompressor", "version": "0.16.0", "method": "gptq"},
        "calibration": None,
        "libraries": {"torch": "2.15.0"},
    }
    (tmp_path / "model.safetensors").write_bytes(b"x")
    write_manifest(tmp_path, new_manifest("quantized_model", **fields), files=["model.safetensors"])
    assert read_manifest(tmp_path, kind="quantized_model")["quantization"]["method"] == "gptq"
    with pytest.raises(ManifestError, match="quantization"):
        new_manifest("quantized_model", **{k: v for k, v in fields.items() if k != "quantization"})


def test_new_manifest_rejects_unknown_kind_and_missing_fields():
    with pytest.raises(ManifestError, match="kind"):
        new_manifest("golden")
    with pytest.raises(ManifestError, match="model_revision"):
        new_manifest("runspec", model_id="org/model", benchmark="math500", split="test")


def test_new_manifest_rejects_unknown_fields():
    with pytest.raises(ManifestError, match="unknown"):
        runspec_manifest(colour="blue")


def test_reader_refuses_another_schema_version(tmp_path):
    write_manifest(tmp_path, runspec_manifest(), files=[write_payload(tmp_path)])
    raw = json.loads((tmp_path / "manifest.json").read_text())
    raw["schema_version"] = 2
    (tmp_path / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(ManifestError, match="schema_version"):
        read_manifest(tmp_path, kind="runspec")


def test_reader_refuses_another_kind(tmp_path):
    write_manifest(tmp_path, runspec_manifest(), files=[write_payload(tmp_path)])
    with pytest.raises(ManifestError, match="kind"):
        read_manifest(tmp_path, kind="traces")


def test_reader_refuses_a_provenance_mismatch(tmp_path):
    write_manifest(tmp_path, runspec_manifest(), files=[write_payload(tmp_path)])
    read_manifest(tmp_path, kind="runspec", expect={"model_id": "org/model"})
    with pytest.raises(ManifestError, match="model_revision"):
        read_manifest(tmp_path, kind="runspec", expect={"model_revision": "c" * 40})


def test_reader_refuses_a_changed_file(tmp_path):
    name = write_payload(tmp_path)
    write_manifest(tmp_path, runspec_manifest(), files=[name])
    (tmp_path / name).write_bytes(b'{"query_id": 1}\n')
    with pytest.raises(ManifestError, match="sha256"):
        read_manifest(tmp_path, kind="runspec")


def test_reader_refuses_a_missing_file(tmp_path):
    name = write_payload(tmp_path)
    write_manifest(tmp_path, runspec_manifest(), files=[name])
    (tmp_path / name).unlink()
    with pytest.raises(ManifestError, match="missing"):
        read_manifest(tmp_path, kind="runspec")


def test_reader_refuses_a_missing_required_field(tmp_path):
    write_manifest(tmp_path, runspec_manifest(), files=[write_payload(tmp_path)])
    raw = json.loads((tmp_path / "manifest.json").read_text())
    del raw["benchmark"]
    (tmp_path / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(ManifestError, match="benchmark"):
        read_manifest(tmp_path, kind="runspec")


def test_inputs_pin_upstream_manifests_by_hash(tmp_path):
    upstream = tmp_path / "runspec"
    write_manifest(upstream, runspec_manifest(), files=[write_payload(upstream)])
    downstream = tmp_path / "traces"
    m = new_manifest(
        "traces",
        model_id="org/model",
        model_revision="a" * 40,
        precision="bf16",
        lm_head_dtype="bf16",
        checkpoint_sha256={"model.safetensors": "d" * 64},
        benchmark="math500",
        split="test",
        seeds=[0],
        sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 32768},
        device={"name": "RTX 4050", "driver": "580", "cuda": "12.9", "sm_count": 20},
        inputs=[upstream],
    )
    assert m["inputs"] == [
        {
            "kind": "runspec",
            "path": str(upstream),
            "manifest_sha256": hashlib.sha256(
                (upstream / "manifest.json").read_bytes()
            ).hexdigest(),
        }
    ]
    write_manifest(downstream, m, files=[write_payload(downstream, "traces.jsonl")])
    read_manifest(downstream, kind="traces", verify_inputs=True)

    # Rewriting the upstream run spec breaks the chain.
    write_manifest(
        upstream, runspec_manifest(split="dev"), files=[write_payload(upstream)], replace=True
    )
    with pytest.raises(ManifestError, match="input"):
        read_manifest(downstream, kind="traces", verify_inputs=True)


def test_writer_refuses_to_overwrite_without_replace(tmp_path):
    write_manifest(tmp_path, runspec_manifest(), files=[write_payload(tmp_path)])
    with pytest.raises(ManifestError, match="exists"):
        write_manifest(tmp_path, runspec_manifest(), files=["queries.jsonl"])
