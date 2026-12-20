"""The reader of measurements.jsonl (docs/SPEC.md §6.7) and its contract with the C++ writer."""

import copy
import json
from pathlib import Path

import pytest

from edgeexit.analysis.measurements import parse_measurement, read_measurements

# Written by nanoinfer::measure::measurement_json() exactly (nanoinfer/tests/measurement_test.cpp).
FIXTURE = Path(__file__).resolve().parents[2] / "nanoinfer/tests/data/measurements.jsonl"


def fixture_record() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8").splitlines()[0])


def test_reads_the_records_the_cpp_writer_writes():
    first, second = read_measurements(FIXTURE)
    assert (first.query_id, first.prompt_tokens, first.output_tokens) == (4, 120, 1024)
    assert first.energy_mj == 512345
    assert first.gpu_time_ms == 85.25 + 19876.5
    assert first.record["gpu"]["clocks_event_reasons"] == ["sw_power_cap", "sw_thermal_slowdown"]
    assert second.record["seed"] is None
    assert second.record["gpu"]["power_limit_mw"] is None


def test_energy_above_the_idle_baseline():
    m = read_measurements(FIXTURE)[0]
    # 13050.5 mW over 19990.75 ms is 260,889.29... mJ.
    assert m.idle_energy_mj == pytest.approx(13050.5 * 19.99075)
    assert m.incremental_energy_mj == pytest.approx(512345 - 13050.5 * 19.99075)


@pytest.mark.parametrize(
    "path, value",
    [
        (("energy_mj",), -1),
        (("energy_mj",), 1.5),
        (("query_id",), True),
        (("seed",), "7"),
        (("time_ms", "decode"), -0.5),
        (("time_ms", "decode"), None),
        (("gpu", "clocks_event_reasons"), [4]),
        (("gpu", "temperature_c", "max"), 67.5),
    ],
)
def test_refuses_a_value_of_the_wrong_type(path, value):
    record = fixture_record()
    target = record
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=path[-1]):
        parse_measurement(record)


def test_refuses_a_missing_or_unknown_field_at_any_depth():
    for mutate in (
        lambda r: r.pop("wall_ms"),
        lambda r: r["gpu"]["sm_clock_mhz"].pop("mean"),
        lambda r: r.update(extra=1),
        lambda r: r["time_ms"].update(verify=0.0),
    ):
        record = copy.deepcopy(fixture_record())
        mutate(record)
        with pytest.raises(ValueError, match="missing|unknown"):
            parse_measurement(record)


def test_refuses_an_empty_file(tmp_path):
    (tmp_path / "measurements.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no records"):
        read_measurements(tmp_path / "measurements.jsonl")
