"""Extracting and grading final answers: known tricky cases, with verdicts decided by hand."""

import json
from pathlib import Path

import pytest

from edgeexit.eval.answers import extract_answer, given_answers, is_correct, mentions
from edgeexit.eval.grade import grade_text

# Answers from edgeexit.eval.reference (HF, issue #20), each cut to its end. "correct" was decided
# by reading the answer. GPQA keeps only the answer line, since its authors ask that questions are
# not posted.
HF_ANSWERS = Path(__file__).parent / "data" / "hf_answers.jsonl"
CHOICES = {"A": "10^-11 eV", "B": "10^-4 eV", "C": "10^-8 eV", "D": "10^-9 eV"}


@pytest.mark.parametrize(
    ("text", "answer", "method"),
    [
        (r"So \boxed{18}.", "18", "boxed"),
        (r"First \boxed{17}, no: \boxed{18}", "18", "boxed"),  # the last box wins
        (
            r"\[\boxed{\left( 3, \frac{\pi}{2} \right)}\]",
            r"\left( 3, \frac{\pi}{2} \right)",
            "boxed",
        ),
        # One answer over several boxes, as R1-Distill wrote for MATH-500 (issue #21).
        ("\\[\n\\boxed{3}, \\boxed{5}, \\boxed{7}\n\\]", "3, 5, 7", "boxed"),
        (r"\boxed{3 + a} \quad \text{and} \quad \boxed{3 - a}", "3 + a, 3 - a", "boxed"),
        (r"\(\boxed{1}\) and \(\boxed{-2}\).", "1, -2", "boxed"),
        (r"so \boxed{2}. Adding 3 gives \boxed{5}", "5", "boxed"),  # steps, not one answer
        (r"\[\boxed{5}\] \[\boxed{5}\]", "5", "boxed"),  # the same answer twice
        (r"\boxed{\{1, 2\}}", r"\{1, 2\}", "boxed"),  # escaped braces are balanced too
        (r"\boxed{5} so \boxed{1", "5", "boxed"),  # a box cut off by the token limit
        (r"\boxed{}", None, None),
        ("**Final Answer:** 18 dollars.", "18 dollars", "stated"),
        ("The answer is **18**.", "18", "stated"),
        (r"The final answer is \(\frac{1}{2}\).", r"\frac{1}{2}", "stated"),
        ("The answer is 3.5. Done", "3.5", "stated"),
        ("The answer is $1,234.", "$1,234", "stated"),
        ("**Answer:** She needs **20 cups** of feed.", "20 cups", "stated"),
        ("Answer: James runs 180 meters each week.", "180", "stated"),
        ("**Final Answer**\n\n18", "18", "stated"),
        ("### Final Answer\n\nIt is \\(18\\) dollars.", "18", "stated"),
        ("The correct option is **B**.", "B", "stated"),
        ("Let me check the answer: it is right.", None, None),  # no answer follows
        ("The answer is 18 or 20.", "18 or 20", "stated"),
        ("We computed 18 eggs.", None, None),  # a bare number is not a final answer
        ("", None, None),
    ],
)
def test_extracts_the_final_answer(text, answer, method):
    got = extract_answer(text)
    assert (got.text, got.method) == (answer, method)


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        (r"It is 117. So the distance is \(3\sqrt{13}\) units.", r"3\sqrt{13}"),
        ("First 13 - 4 = 9.\n\nShe makes $18 every day.", "$18"),
        ("She sells 9 eggs at 2 dollars each.", None),  # which number is the answer?
        ("She pays $5 and gets $7 back.", None),
        ("So it is $x+1$ in the end.", "x+1"),
        ("I cannot solve this problem.", None),
        ("", None),
    ],
)
def test_reads_a_conclusion_without_a_box(text, answer):
    got = extract_answer(text, conclusion=True)
    assert (got.text, got.method) == (answer, "concluded" if answer else None)
    assert extract_answer(text).text is None


@pytest.mark.parametrize(
    ("gold", "answer"),
    [
        (r"\frac{1}{2}", "0.5"),
        (r"\frac{1}{2}", r"\dfrac12"),
        (r"\frac{1}{2}", "1/2"),
        (r"3\frac{1}{2}", "3.5"),
        (r"11\sqrt2", r"11\sqrt{2}"),
        (r"\left( 3, \frac{\pi}{2} \right)", r"(3, \frac{\pi}{2})"),
        ("x^2+2x+1", "(x+1)^2"),
        ("18", r"\$18"),
        ("18", "$18"),
        ("18", "18."),
        ("18", r"18 \text{ dollars}"),
        ("18", "18 dollars"),
        ("1234", "1,234"),
        (r"10,\!080", "10080"),
        (r"10,\!080", r"10\,080"),
        ("1234567", r"1\,234\,567"),
        ("5000000", "5 million"),
        ("5000000", r"\$5 \text{ million}"),
        (r"90^\circ", "90"),
        (r"10\%", "10"),
        ("70", "070"),
        ("70", "m+n=70"),
        ("1,-2", "-2, 1"),  # solutions of an equation have no order
        (r"x \in [-2,7]", "[-2,7]"),
        (r"\text{Evelyn}", "Evelyn"),
        (r"\text{(C)}", "C"),
        ("4210_{5}", "4210_5"),
        ("4210_{5}", "4210"),
        (
            r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}",
            r"\begin{bmatrix} 1 \\ 2 \end{bmatrix}",
        ),
    ],
)
def test_accepts_other_spellings_of_the_gold_answer(gold, answer):
    assert is_correct(gold, answer)


@pytest.mark.parametrize(
    ("gold", "answer"),
    [
        ("18", "17"),
        ("18", r"18 \text{ and } 20"),
        ("(3,4)", "(4,3)"),
        ("[1,2)", "(1,2)"),
        ("1,-2", "1"),
        (r"\pi", "3.14"),
        (r"\text{Evelyn}", r"\text{Bob}"),
        (r"\text{(C)}", "B"),
        ("4210_{5}", "4210_{6}"),
        ("18", r"\frac{"),
        ("18", "?"),
        ("5", "5 million"),
        ("5", r"5 \text{ million}"),
        ("18", "18 or 20"),
    ],
)
def test_rejects_wrong_answers(gold, answer):
    assert not is_correct(gold, answer)


COLUMN = r"\begin{pmatrix} -18 \\ -49 \\ 96 \end{pmatrix}"


@pytest.mark.parametrize(
    ("gold", "answer", "correct"),
    [
        (COLUMN, "(-18, -49, 96)", True),  # as R1-Distill wrote for MATH-500 (issue #21)
        ("(-18, -49, 96)", COLUMN, True),
        (COLUMN, r"\left( -18, -49, 96 \right)", True),
        (
            r"\begin{pmatrix} -1/3 \\ 2/3 \end{pmatrix}",
            r"\left(-\dfrac{1}{3}, \frac{2}{3}\right)",
            True,
        ),
        (COLUMN, "(-18, 96, -49)", False),  # the order counts
        (COLUMN, "(-18, -49)", False),
        (COLUMN, r"\{-18, -49, 96\}", False),  # a set has no order
        (COLUMN, r"\begin{pmatrix} -18 & -49 & 96 \end{pmatrix}", False),  # a row is not a column
        (r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}", "(1, 2, 3, 4)", False),
    ],
)
def test_reads_a_column_vector_written_as_coordinates(gold, answer, correct):
    assert is_correct(gold, answer) is correct


@pytest.mark.parametrize(
    "answer",
    [
        "B",
        "(B)",
        "B.",
        r"\text{B}",
        r"\textbf{(B)}",
        "B. 10^-4 eV",
        "Option B",
        "10^-4 eV",
        "**B**",
        "B because it is larger",
        "B, since it is larger",
    ],
)
def test_reads_a_multiple_choice_letter(answer):
    assert is_correct("B", answer, choices=CHOICES)


@pytest.mark.parametrize(
    "answer",
    [
        "C",
        "10^-8 eV",
        "Both",
        "A or B",
        "B) or C)",
        "B, C",
        "A because B is small",
        "b-decay",
        "E",
        "10^-5 eV",
    ],
)
def test_rejects_other_choices(answer):
    assert not is_correct("B", answer, choices=CHOICES)


def test_lists_every_answer_given_on_the_way():
    text = "So the answer is 12. Wait, no.\nHmm, \\boxed{18}? Then the answer would be 20."
    assert given_answers(text) == ["18", "12"]


@pytest.mark.parametrize(
    ("gold", "text", "found"),
    [
        ("18", "that gives 18. Wait", True),
        ("18", "that gives 180 or 2.18 or 18.5", False),
        ("5", "so x=-5, or x = -5", False),
        ("4", "13 - 4 = 9", True),
        ("5", "the ratio 5/7", False),
        ("2", "take x^2", False),
        ("1234", "a total of 1,234 eggs", True),
        ("3\\sqrt{13}", "so 3√13, right?", True),
        (r"\frac{14}{3}", "which is 14/3", True),
        (r"\text{Evelyn}", "It must be Evelyn, but", True),
        (r"\left( 3, \frac{\pi}{2} \right)", "(3, π/2)", True),
    ],
)
def test_finds_the_gold_answer_in_reasoning(gold, text, found):
    assert mentions(gold, text) is found


@pytest.mark.parametrize(
    "sample",
    [json.loads(line) for line in HF_ANSWERS.read_text(encoding="utf-8").splitlines()],
    ids=lambda s: f"{s['run']}-{s['source_id']}",
)
def test_agrees_with_verdicts_by_hand_on_hf_answers(sample):
    choices = {k: f"choice {k}" for k in "ABCD"} if sample["benchmark"] == "gpqa_diamond" else None
    query = {"gold_answer": sample["gold_answer"], "meta": {"choices": choices} if choices else {}}
    finished = sample["finish_reason"] == "eos"
    grade = grade_text(query, "", sample["final_text"], finished=finished)
    assert grade["correct"] is sample["correct"]
    assert grade["grading_error"] is None
