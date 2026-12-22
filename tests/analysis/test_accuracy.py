"""Comparing graded runs with published accuracy."""

import json

import pytest

from edgeexit.analysis.accuracy import compare, main, markdown_table, summarize_run, wilson
from edgeexit.manifest import file_sha256
from edgeexit.paths import CONFIG_DIR
from edgeexit.runspec.config import load_yaml

BASELINES = [
    {"ref": "[3]", "source": "x", "bf16": {"accuracy": 70.0, "std": 1.5}},
    {"ref": "[4]", "source": "y", "bf16": {"accuracy": 80.0, "tokens": 150}},
]


def run(precision, correct, tokens=(100, 200, 300, 600), **fields):
    grades = [
        {
            "query_id": i,
            "seed": 0,
            "correct": c,
            "output_tokens": t,
            "think_end_pos": None if t == 600 else t - 50,
        }
        for i, (c, t) in enumerate(zip(correct, tokens, strict=True))
    ]
    return {
        "run_id": f"grade-{precision}",
        "model_id": "m",
        "model_revision": "r",
        "benchmark": "math500",
        "split": "test",
        "sampling": {"max_new_tokens": 600},
        "runspec": {"manifest_sha256": "s"},
        "precision": precision,
        "traces": [{"path": f"/nowhere/{precision}/seed0"}],
        "grades": grades,
        "summary": {
            "queries": len(grades),
            "pass_at_1": sum(correct) / len(correct),
            "errors": correct.count(False),
            "max_tokens": 1,
            "overthinking_stated": 0,
            "overthinking_mentioned": 1,
        },
    } | fields


def test_wilson_matches_a_worked_example():
    # Newcombe (1998), Statist. Med. 17:857-872, Table I, method 3: 81 of 263.
    low, high = wilson(81, 263)
    assert (round(low, 4), round(high, 4)) == (0.2553, 0.3662)


def test_compares_each_precision_with_its_published_numbers():
    rows = compare([run("bf16", [True, True, True, False]), run("w3", [True] * 4)], BASELINES)
    assert rows[0]["accuracy"] == 75.0
    assert (rows[0]["tokens_mean"], rows[0]["tokens_median"]) == (300, 250)
    assert rows[0]["reasoning_tokens_mean"] == 262.5  # 50, 150, 250, and all 600 of the cut-off one
    assert [(p["ref"], p["difference"]) for p in rows[0]["published"]] == [
        ("[3]", 5.0),
        ("[4]", -5.0),
    ]
    assert rows[1]["published"] == []
    table = markdown_table(rows, "acc-x")
    assert "70.0 ± 1.5 (+5.0)" in table and "80.0 (-5.0)" in table and "acc-x" in table


def test_refuses_runs_that_cannot_be_compared():
    a = run("bf16", [True] * 4)
    with pytest.raises(ValueError, match="benchmark"):
        compare([a, run("w3", [True] * 4, benchmark="gsm8k")], BASELINES)
    with pytest.raises(ValueError, match="sampling"):
        compare([a, run("w3", [True] * 4, sampling={"max_new_tokens": 64})], BASELINES)
    with pytest.raises(ValueError, match="same precision"):
        compare([a, a], BASELINES)
    with pytest.raises(ValueError, match="same queries"):
        compare([a, run("w3", [True] * 3, tokens=(1, 2, 3))], BASELINES)


def test_published_numbers_name_their_source():
    for benchmarks in load_yaml(CONFIG_DIR / "baselines.yaml").values():
        for papers in benchmarks.values():
            assert all("arXiv:" in p["source"] and "Table" in p["source"] for p in papers)


def test_cli_reads_grading_runs_and_refuses_changed_records(tmp_path):
    r = run("bf16", [True, True, True, False])
    d = tmp_path / r["run_id"]
    d.mkdir()
    grades = d / "grades.jsonl"
    grades.write_text("".join(json.dumps(g) + "\n" for g in r.pop("grades")))
    (d / "results.json").write_text(json.dumps(r | {"grades_sha256": file_sha256(grades)}))
    assert main([str(d), "--out", str(tmp_path / "out")]) == 0
    (out,) = (tmp_path / "out").iterdir()
    assert json.loads((out / "results.json").read_text())["rows"][0]["accuracy"] == 75.0
    grades.write_text(grades.read_text() + "\n")
    with pytest.raises(ValueError, match="is not the file"):
        main([str(d), "--out", str(tmp_path / "out")])


def test_more_seeds_do_not_narrow_the_interval():
    one = run("bf16", [True, True, True, False])
    two = run("bf16", [True, True, True, False])
    two["grades"] = one["grades"] + [g | {"seed": 1} for g in one["grades"]]
    assert summarize_run(two)["accuracy_ci95"] == summarize_run(one)["accuracy_ci95"]


def test_reads_the_speed_of_every_seed_or_none(tmp_path):
    r = run("bf16", [True] * 4, traces=[{"path": str(tmp_path / f"seed{s}")} for s in (0, 1)])
    log = (
        "0.0 $ nanoinfer generate --batch 2\n1800.0 CUDA graphs: off\n"
        "3600.0 [1/1] query 0: 3600 tokens, eos\n"
    )
    (tmp_path / "seed0.log").write_text(log)
    assert summarize_run(r)["speed"] is None
    (tmp_path / "seed1.log").write_text(log)
    speed = summarize_run(r)["speed"]
    assert (speed["tokens_per_second"], speed["gpu_hours"]) == (2.0, 2.0)
    assert speed["settings"] == ["batch 2"]
