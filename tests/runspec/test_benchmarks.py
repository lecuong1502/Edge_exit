"""Benchmark readers, on small synthetic files in each source format."""

import csv
import json

import pytest

from edgeexit.runspec.benchmarks import read_queries
from edgeexit.runspec.config import load_benchmarks

BENCH = load_benchmarks()


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_math500_keeps_order_answer_and_metadata(tmp_path):
    f = write_jsonl(
        tmp_path / "test.jsonl",
        [
            {
                "problem": "P0",
                "solution": "S",
                "answer": "\\frac{1}{2}",
                "subject": "Algebra",
                "level": 3,
                "unique_id": "test/algebra/1.json",
            },
            {
                "problem": "P1",
                "solution": "S",
                "answer": "7",
                "subject": "Geometry",
                "level": 5,
                "unique_id": "test/geometry/2.json",
            },
        ],
    )
    qs = read_queries(BENCH["math500"], [f])
    assert [q.source_id for q in qs] == ["test/algebra/1.json", "test/geometry/2.json"]
    assert qs[0].gold_answer == "\\frac{1}{2}"
    assert qs[0].prompt == BENCH["math500"].render(problem="P0")
    assert qs[1].meta == {"subject": "Geometry", "level": 5}


def test_gsm8k_takes_the_number_after_the_marker(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    f = tmp_path / "test.parquet"
    pq.write_table(
        pa.table({"question": ["Q0", "Q1"], "answer": ["a\nb\n#### 1,234", "c\n#### -5"]}), f
    )
    qs = read_queries(BENCH["gsm8k"], [f])
    assert [q.gold_answer for q in qs] == ["1234", "-5"]
    assert [q.source_id for q in qs] == ["test-0000", "test-0001"]
    assert qs[1].prompt == BENCH["gsm8k"].render(problem="Q1")


def test_aime_reads_both_parts_in_order(tmp_path):
    i = write_jsonl(tmp_path / "aime2025-I.jsonl", [{"question": "A", "answer": "70"}])
    ii = write_jsonl(
        tmp_path / "aime2025-II.jsonl",
        [{"question": "B", "answer": "468"}, {"question": "C", "answer": "49"}],
    )
    qs = read_queries(BENCH["aime2025"], [i, ii])
    assert [q.source_id for q in qs] == ["2025-I-01", "2025-II-01", "2025-II-02"]
    assert [q.gold_answer for q in qs] == ["70", "468", "49"]


def write_gpqa(path, n):
    cols = [
        "Record ID",
        "Question",
        "Correct Answer",
        "Incorrect Answer 1",
        "Incorrect Answer 2",
        "Incorrect Answer 3",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for k in range(n):
            w.writerow(
                {
                    "Record ID": f"rec{k}",
                    "Question": f" Q{k} ",
                    "Correct Answer": "right",
                    "Incorrect Answer 1": "w1",
                    "Incorrect Answer 2": "w2",
                    "Incorrect Answer 3": "w3",
                }
            )
    return path


def test_gpqa_shuffles_choices_deterministically_and_tracks_the_gold_letter(tmp_path):
    f = write_gpqa(tmp_path / "gpqa_diamond.csv", 40)
    qs = read_queries(BENCH["gpqa_diamond"], [f])
    again = read_queries(BENCH["gpqa_diamond"], [f])
    assert [q.prompt for q in qs] == [q.prompt for q in again]
    letters = set()
    for q in qs:
        choices = q.meta["choices"]
        assert sorted(choices.values()) == ["right", "w1", "w2", "w3"]
        assert choices[q.gold_answer] == "right"
        assert f"\n{q.gold_answer}. right\n" in q.prompt
        assert "question: Q" in q.prompt  # surrounding whitespace stripped
        letters.add(q.gold_answer)
    assert letters == {"A", "B", "C", "D"}  # the correct answer is not always in one slot
    assert qs[0].source_id == "rec0"


def test_gpqa_shuffle_depends_on_the_seed(tmp_path):
    from dataclasses import replace

    f = write_gpqa(tmp_path / "gpqa_diamond.csv", 40)
    a = [q.gold_answer for q in read_queries(BENCH["gpqa_diamond"], [f])]
    b = [q.gold_answer for q in read_queries(replace(BENCH["gpqa_diamond"], choice_seed=1), [f])]
    assert a != b


def test_every_config_format_has_a_reader():
    from edgeexit.runspec.benchmarks import _READERS
    from edgeexit.runspec.config import BENCHMARK_FORMATS

    assert set(BENCHMARK_FORMATS) == set(_READERS)
