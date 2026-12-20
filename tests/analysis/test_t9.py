"""T9: run-to-run variation of energy on a fixed workload (docs/SPEC.md §9)."""

import copy
import json
from pathlib import Path

import pytest

from edgeexit.analysis.t9 import main, spread

FIXTURE = Path(__file__).resolve().parents[2] / "nanoinfer/tests/data/measurements.jsonl"


def write_run(directory: Path, energies: list[int], tokens: list[int] | None = None) -> Path:
    """A run of len(energies) queries, each 1 s long at an idle power of 10 W."""
    base = json.loads(FIXTURE.read_text(encoding="utf-8").splitlines()[0])
    directory.mkdir(parents=True)
    lines = []
    for q, energy in enumerate(energies):
        r = copy.deepcopy(base)
        r["query_id"] = q
        r["energy_mj"] = energy
        r["wall_ms"] = 1000.0
        r["idle_power_mw"] = 10000.0
        r["output_tokens"] = (tokens or [100] * len(energies))[q]
        lines.append(json.dumps(r))
    (directory / "measurements.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def test_spread_is_the_range_over_the_median():
    assert spread([100.0, 102.0, 104.0]) == pytest.approx(4 / 102)
    assert spread([5.0, 5.0, 5.0]) == 0.0
    assert spread([0.0, 0.0, 0.0]) == 0.0


def test_passes_runs_whose_total_energy_varies_less_than_the_target(tmp_path, capsys):
    runs = [
        write_run(tmp_path / "a", [50000, 30000]),  # 80,000 mJ in all.
        write_run(tmp_path / "b", [51000, 30000]),  # 81,000
        write_run(tmp_path / "c", [49000, 33000]),  # 82,000
    ]
    out = tmp_path / "t9.json"
    assert main([*map(str, runs), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["queries"] == 2
    energy = report["metrics"]["energy_mj"]
    assert energy["per_run"] == [80000.0, 81000.0, 82000.0]
    assert energy["spread"] == pytest.approx(2000 / 81000)
    # Each query used 10 W x 1 s = 10,000 mJ idle.
    assert report["metrics"]["incremental_energy_mj"]["per_run"] == [60000.0, 61000.0, 62000.0]
    assert report["per_query_energy_spread"]["max"] == pytest.approx(3000 / 30000)
    assert report["within_target"] is True
    assert "T9: PASS" in capsys.readouterr().err


def test_fails_runs_that_vary_more_than_the_target(tmp_path, capsys):
    runs = [write_run(tmp_path / n, [e]) for n, e in (("a", 100000), ("b", 100000), ("c", 106000))]
    assert main([*map(str, runs)]) == 1
    assert "T9: FAIL" in capsys.readouterr().err
    assert main([*map(str, runs), "--target", "0.1"]) == 0


def test_refuses_fewer_than_three_runs_or_another_workload(tmp_path, capsys):
    a = write_run(tmp_path / "a", [1000, 1000])
    b = write_run(tmp_path / "b", [1000, 1000])
    assert main([str(a), str(b)]) == 2
    assert "at least 3 runs" in capsys.readouterr().err
    other = write_run(tmp_path / "c", [1000, 1000], tokens=[100, 99])
    assert main([str(a), str(b), str(other)]) == 2
    assert "did not run the workload" in capsys.readouterr().err
