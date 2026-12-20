"""Calibration and perplexity windows (configs/quant.yaml)."""

import pytest

from edgeexit.quant.data import (
    calibration_windows,
    document_ids,
    reasoning_documents,
    wikitext_ids,
    windows,
)


def encode(text):  # One token per character, so lengths are easy to reason about.
    return [ord(c) for c in text]


def test_calibration_windows_are_drawn_from_long_documents_with_the_seed():
    texts = ["short", "a" * 30, "b" * 50, "\u00e9" * 6]  # 6 characters, 12 UTF-8 bytes
    got = calibration_windows(texts, encode, samples=20, seq_len=10, seed=0)
    assert len(got) == 20 and all(len(w) == 10 for w in got)
    assert {chr(w[0]) for w in got} == {"a", "b"}  # never "short", never too short for 10
    assert got == calibration_windows(texts, encode, samples=20, seq_len=10, seed=0)
    assert got != calibration_windows(texts, encode, samples=20, seq_len=10, seed=1)


def test_calibration_refuses_texts_with_no_long_document():
    with pytest.raises(ValueError, match="10 tokens"):
        calibration_windows(["short"], encode, samples=1, seq_len=10, seed=0)


def test_windows_do_not_overlap_and_drop_the_tail():
    assert windows(list(range(7)), 3) == [[0, 1, 2], [3, 4, 5]]
    assert windows(list(range(7)), 3, limit=1) == [[0, 1, 2]]


def test_wikitext_lines_are_joined_with_blank_lines():
    assert wikitext_ids([{"text": "a"}, {"text": "b"}], encode) == encode("a\n\nb")


def row(problem, generations, complete, correct):
    return {
        "problem": problem,
        "generations": generations,
        "is_reasoning_complete": complete,
        "correctness_math_verify": correct,
    }


def test_reasoning_documents_take_the_first_complete_correct_generation_of_unseen_problems():
    rows = [
        row("What is 1+1?", ["<think>two", "<think>2"], [True, True], [False, True]),
        row("A  benchmark\nproblem", ["<think>x"], [True], [True]),
        row("Unsolved", ["<think>?"], [False], [True]),
        row("Q", ["<think>y"], [True], [True]),
    ]
    prompts = ["Solve: A benchmark problem\nPlease reason step by step."]
    assert list(reasoning_documents(rows, prompts)) == [
        "What is 1+1?\n\n<think>2",
        "Q\n\n<think>y",
    ]


def test_document_ids_stop_once_they_have_enough_tokens():
    assert document_ids(["ab", "cd", "ef"], encode, 5) == encode("ab\n\ncd\n\n")
    with pytest.raises(ValueError, match="fewer than 100"):
        document_ids(["ab"], encode, 100)
