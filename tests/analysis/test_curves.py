"""Accuracy-vs-token curves: joining exit decisions with graded traces and exit answers."""

import json

import pytest

from edgeexit.analysis.curves import curves, main, requests
from edgeexit.manifest import ManifestError, file_sha256, new_manifest, write_manifest

COMMON = {"model_id": "test/tiny", "model_revision": "abc", "benchmark": "bench", "split": "test"}
RUN = {**COMMON, "precision": "bf16", "sampling": {"temperature": 0.6}}
ENGINE = {"lm_head_dtype": "bf16", "checkpoint_sha256": {}, "device": {}, "sampling": {}}
CONFIGS = [("never", None, {}), ("budget", 0, {"tokens": 10}), ("budget", 0, {"tokens": 20})]


def write_lines(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def data_dir(root, name, kind, files, inputs=(), **fields):
    out = root / name
    out.mkdir(exist_ok=True)
    for file, records in files.items():
        write_lines(out / file, records)
    fields = {**COMMON, "precision": "bf16", "seeds": [7], **fields}
    write_manifest(out, new_manifest(kind, inputs=list(inputs), **fields), files=list(files))
    return out


def pin(directory):
    return {
        "path": str(directory),
        "manifest_sha256": file_sha256(directory / "manifest.json"),
    }


def run_dir(root, name, kind, records, **inputs):
    out = root / name
    out.mkdir()
    write_lines(out / f"{kind}.jsonl", records)
    results = {
        "run_id": name,
        **RUN,
        **inputs,
        f"{kind}_sha256": file_sha256(out / f"{kind}.jsonl"),
    }
    (out / "results.json").write_text(json.dumps(results))
    return out


def grade(query_id, correct, tokens):
    return {"query_id": query_id, "seed": 7, "correct": correct, "output_tokens": tokens}


class Files:
    """Two traces of 100 and 15 tokens; the first is right. Budgets 10 and 20."""

    def __init__(self, root):
        self.root = root
        root.mkdir(exist_ok=True)
        lines = {"traces.jsonl": [{"of": root.name}]}
        self.traces = data_dir(root, "traces", "traces", lines, **ENGINE)
        (root / "signals").mkdir()
        (root / "signals" / "signals").mkdir()
        # Trace 0 has 10 checkpoints of 5 probe tokens, and trace 1 none.
        costs = [
            {"query_id": 0, "seed": 7, "positions": list(range(10)), "probe_tokens": 50},
            {"query_id": 1, "seed": 7, "positions": [], "probe_tokens": 0},
        ]
        self.signals = data_dir(
            root,
            "signals",
            "signals",
            {"signals/s@1.jsonl": costs},
            [self.traces],
            extractors=["s@1"],
            **ENGINE,
        )
        self.grades = self.grading("grades", self.traces, [(0, True, 100), (1, False, 15)])
        self.decisions = self.decide("decisions", CONFIGS, [None, None, 10, 10, 20, None])
        self.answers = data_dir(root, "answers", "answers", {}, [self.traces], **ENGINE)
        self.labels = self.label("labels", [(0, 10, False, 4), (0, 20, True, 6), (1, 10, True, 2)])

    def grading(self, name, traces, rows):
        return run_dir(self.root, name, "grades", [grade(*r) for r in rows], traces=[pin(traces)])

    def decide(self, name, configs, exits, extractor=None):
        head = [
            {"config": i, "rule": rule, "extractor": extractor, "exit_suffix_id": s, "params": p}
            for i, (rule, s, p) in enumerate(configs)
        ]
        decisions = [
            {
                "query_id": i % 2,
                "seed": 7,
                "rule": configs[i // 2][0],
                "config": i // 2,
                "exit_pos": p,
                "exit_suffix_id": None if p is None else 0,
                "checkpoints_evaluated": 3,
            }
            for i, p in enumerate(exits)
        ]
        files = {"configs.jsonl": head, "decisions.jsonl": decisions}
        return data_dir(self.root, name, "decisions", files, [self.signals], extractors=["s@1"])

    def label(self, name, rows):
        records = [
            {
                "query_id": q,
                "seed": 7,
                "position": p,
                "exit_suffix_id": 0,
                "correct": correct,
                "answer_tokens": tokens,
            }
            for q, p, correct, tokens in rows
        ]
        return run_dir(self.root, name, "labels", records, answers=pin(self.answers))


@pytest.fixture
def files(tmp_path):
    return Files(tmp_path)


def test_requests_are_the_distinct_exits_of_every_config(files):
    more = files.decide("more", CONFIGS[1:2], [10, None])
    assert requests([files.decisions, more]) == [
        {"query_id": 0, "position": 10, "exit_suffix_id": 0},
        {"query_id": 0, "position": 20, "exit_suffix_id": 0},
        {"query_id": 1, "position": 10, "exit_suffix_id": 0},
    ]


def test_requests_are_for_one_set_of_traces(files):
    other = Files(files.root / "seed8")
    with pytest.raises(ValueError, match="several sets of traces"):
        requests([files.decisions, other.decisions])


def test_probe_tokens_are_those_of_the_checkpoints_read(files):
    decisions = files.decide("probing", [("k_identical", 0, {"k": 2})], [10, 10], "s@1")
    (row,) = curves(files.grades, [decisions], [files.labels])
    assert (row["checkpoints_mean"], row["probe_tokens_mean"]) == (3, 3 * 5 / 2)


def test_each_config_takes_the_answer_at_its_exit_or_the_whole_trace(files):
    rows = curves(files.grades, [files.decisions], [files.labels])
    never, ten, twenty = rows
    assert (never["rule"], never["accuracy"], never["tokens_mean"]) == ("never", 50.0, 57.5)
    assert never["exits"] == 0
    # Budget 10: the first trace loses its right answer, the second gains one.
    assert (ten["accuracy"], ten["tokens_mean"]) == (50.0, (10 + 4 + 10 + 2) / 2)
    assert (ten["exits"], ten["lost"], ten["gained"]) == (2, 1, 1)
    # Budget 20: the second trace is shorter, so it runs to its own end.
    assert (twenty["accuracy"], twenty["tokens_mean"]) == (50.0, (20 + 6 + 15) / 2)
    assert (twenty["exits"], twenty["lost"], twenty["gained"]) == (1, 0, 0)
    assert twenty["params"] == {"tokens": 20}
    assert twenty["checkpoints_mean"] == 3
    low, high = twenty["accuracy_ci95"]
    assert 0 < low < 50 < high < 100


def test_a_run_of_other_prompts_is_a_point_of_its_own(files):
    nothinking = data_dir(files.root, "nt", "traces", {"traces.jsonl": [{}]}, **ENGINE)
    run = files.grading("nt-grades", nothinking, [(0, True, 5), (1, True, 7)])
    row = curves(files.grades, [files.decisions], [files.labels], {"nothinking": run})[-1]
    assert (row["point"], row["accuracy"], row["tokens_mean"]) == ("nothinking", 100.0, 6.0)
    assert (row["lost"], row["gained"], row["exits"]) == (0, 1, 0)
    with pytest.raises(ValueError, match="not a run of its own"):
        curves(files.grades, [files.decisions], [files.labels], {"nothinking": files.grades})
    short = files.grading("nt-short", nothinking, [(0, True, 5)])
    with pytest.raises(ValueError, match="same queries"):
        curves(files.grades, [files.decisions], [files.labels], {"nothinking": short})


def test_refuses_files_that_do_not_belong_together(files):
    labels = files.label("few", [(0, 10, False, 4)])
    with pytest.raises(ValueError, match="2 exits have no graded answer"):
        curves(files.grades, [files.decisions], [labels])
    other = data_dir(files.root, "other", "traces", {"traces.jsonl": [{}]}, **ENGINE)
    grades = files.grading("other-grades", other, [(0, True, 100), (1, False, 15)])
    with pytest.raises(ManifestError, match="other traces"):
        curves(grades, [files.decisions], [files.labels])
    partial = files.grading("three", files.traces, [(0, True, 9), (1, True, 9), (2, True, 9)])
    with pytest.raises(ValueError, match="same queries"):
        curves(partial, [files.decisions], [files.labels])
    path = files.answers / "manifest.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ManifestError, match="changed"):
        curves(files.grades, [files.decisions], [files.labels])


def test_cli(files, capsys):
    out = files.root / "requests.jsonl"
    assert main(["requests", str(files.decisions), "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 3
    argv = ["build", "--grades", str(files.grades), "--decisions", str(files.decisions)]
    argv += ["--labels", str(files.labels), "--out", str(files.root / "curves")]
    assert main(argv) == 0
    (run,) = (files.root / "curves").iterdir()
    results = json.loads((run / "results.json").read_text())
    assert [r["rule"] for r in results["rows"]] == ["never", "budget", "budget"]
    assert results["precision"] == "bf16"
    table = (run / "table.md").read_text()
    assert "| budget (tokens=20) | — | 50.0" in table
    assert table in capsys.readouterr().out
