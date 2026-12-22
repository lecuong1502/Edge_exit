"""Extracting and grading final answers: known tricky cases, with verdicts decided by hand."""

import pytest

from edgeexit.eval.answers import extract_answer, is_correct, mentions, stated_answers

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
        (r"\boxed{\{1, 2\}}", r"\{1, 2\}", "boxed"),  # escaped braces are balanced too
        (r"\boxed{5} so \boxed{1", "5", "boxed"),  # a box cut off by the token limit
        (r"\boxed{}", None, None),
        ("**Final Answer:** 18 dollars.", "18 dollars", "stated"),
        ("The answer is **18**.", "18", "stated"),
        (r"The final answer is \(\frac{1}{2}\).", r"\frac{1}{2}", "stated"),
        ("The answer is 3.5. Done", "3.5", "stated"),
        ("The answer is $1,234.", "$1,234", "stated"),
        ("We computed 18 eggs.", None, None),  # a bare number is not a final answer
        ("", None, None),
    ],
)
def test_extracts_the_final_answer(text, answer, method):
    got = extract_answer(text)
    assert (got.text, got.method) == (answer, method)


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
        ("18", "18 or 20"),
    ],
)
def test_rejects_wrong_answers(gold, answer):
    assert not is_correct(gold, answer)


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
    ],
)
def test_reads_a_multiple_choice_letter(answer):
    assert is_correct("B", answer, choices=CHOICES)


@pytest.mark.parametrize("answer", ["C", "10^-8 eV", "Both", "A or B", "b-decay", "E", "10^-5 eV"])
def test_rejects_other_choices(answer):
    assert not is_correct("B", answer, choices=CHOICES)


def test_lists_every_answer_stated_on_the_way():
    text = "So the answer is 12. Wait, no.\nHmm, \\boxed{18}? Then the answer would be 20."
    assert stated_answers(text) == ["18", "12"]


@pytest.mark.parametrize(
    ("gold", "text", "found"),
    [
        ("18", "that gives 18. Wait", True),
        ("18", "that gives 180 or 2.18 or 18.5", False),
        ("1234", "a total of 1,234 eggs", True),
        ("3\\sqrt{13}", "so 3√13, right?", True),
        (r"\frac{14}{3}", "which is 14/3", True),
        (r"\text{Evelyn}", "It must be Evelyn, but", True),
        (r"\left( 3, \frac{\pi}{2} \right)", "(3, π/2)", True),
    ],
)
def test_finds_the_gold_answer_in_reasoning(gold, text, found):
    assert mentions(gold, text) is found
