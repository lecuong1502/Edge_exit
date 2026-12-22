"""Running the engine in slots, and the speed read back from its log."""

import sys

import pytest

from edgeexit.analysis.generate import parse_run, run_logged, throughput


def test_adds_up_the_speed_of_finished_batches_over_slots(tmp_path):
    log = tmp_path / "seed0.log"
    log.write_text(
        "100.0 $ nanoinfer generate\n"
        "130.0 loading weights from x\n"
        "140.0 CUDA graphs: 14 captured, for 1 to 2 rows, 56 MiB\n"
        "150.0 [1/4] query 0: 300 tokens, eos\n"
        "150.0 [2/4] query 1: 700 tokens, eos\n"
        "155.0 stopped: out of time\n"  # 5 s of an unfinished batch
        "900.0 $ nanoinfer generate\n"
        "930.0 resuming after 2 of 4 queries\n"
        "940.0 CUDA graphs: 14 captured, for 1 to 2 rows, 56 MiB\n"
        "960.0 [3/4] query 2: 500 tokens, max_tokens\n"
        "960.0 [4/4] query 3: 1500 tokens, eos\n"
        "960.0 generated 2000 tokens in 20.0 s, 100.0 tokens/s\n"
    )
    t = throughput(log)
    assert (t.tokens, t.seconds) == (3000, 30.0)
    assert t.tokens_per_second == 100.0


def test_refuses_a_log_without_a_finished_query(tmp_path):
    log = tmp_path / "seed0.log"
    log.write_text("100.0 $ nanoinfer generate\n")
    with pytest.raises(ValueError, match="no finished query"):
        throughput(log)


def test_appends_timed_lines_and_returns_the_exit_code(tmp_path):
    log = tmp_path / "a" / "seed0.log"
    for code in (0, 3):
        command = [sys.executable, "-c", f"print('hello'); raise SystemExit({code})"]
        assert run_logged(command, log) == code
    lines = log.read_text().splitlines()
    assert [line.split(" ", 1)[1] for line in lines if "$" not in line] == ["hello", "hello"]
    assert all(float(line.split()[0]) > 0 for line in lines)


def test_stops_the_engine_when_time_runs_out(tmp_path):
    log = tmp_path / "seed0.log"
    command = [sys.executable, "-uc", "import time; print('on'); time.sleep(60)"]
    assert run_logged(command, log, seconds=1.0) is None
    assert log.read_text().endswith("stopped: out of time\n")


def test_parses_a_run():
    assert parse_run("w4-awq:3") == ("w4-awq", 3, False)
    assert parse_run("bf16:2:direct") == ("bf16", 2, True)
    for bad in ("bf16", "bf16:2:fast", "bf16:x"):
        with pytest.raises(ValueError):
            parse_run(bad)
