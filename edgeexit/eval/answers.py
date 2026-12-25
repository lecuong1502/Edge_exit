"""Find the answer in a model's text, and compare it with the gold answer (docs/SPEC.md §6.10).

Every benchmark prompt asks for the answer in ``\\boxed{}`` (configs/benchmarks.yaml). Math answers
are compared by math-verify, multiple-choice ones by their letter.

Offline only: this module never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Answer:
    text: str | None  # None if the text gives no answer
    method: str | None  # "boxed", "stated", "concluded", or None


_BOX = "\\boxed{"
# A "$" before a digit opens no math here if the next one is also a price: "$5 and $7".
_MATH = (
    r"\\\((?P<paren>.+?)\\\)|\\\[(?P<bracket>.+?)\\\]|\$\$(?P<display>.+?)\$\$"
    r"|(?<!\\)\$(?P<dollar>[^$\n]+)(?<!\\)\$(?!\d)"
)
_SPAN = re.compile(_MATH + r"|\*\*(?P<bold>[^*\n]+)\*\*", re.DOTALL)
_NUMBER = re.compile(r"(?<![\w.])-?(?:\\?\$)?\d[\d,]*(?:\.\d+)?(?:/\d+)?")
# "The answer is X", "Final Answer: X", "**Answer:** X". X is the math or bold span that comes next,
# or else the rest of the sentence. A "." ends a sentence only before white space, so "3.5" stays
# whole.
_STATED = re.compile(
    r"(?:\b(?:answer|(?:correct|right|best) (?:option|choice))\b[*\s]*(?:is|=|:)"
    r"|\bfinal answer\**[ \t]*\n)[*\s:]*"  # the second is a heading above the answer
    rf"(?:{_MATH}|(?P<plain>[^\n]+?)(?=[.;!?](?:\s|$)|\n|$))",
    re.IGNORECASE | re.DOTALL,
)


# "check the answer: it is right" gives no answer.
_CLAUSE = re.compile(r"[a-z]+(?:\s+[A-Za-z]+){2,}")


# What may stand between the boxes of one answer: "\\boxed{1} \\text{ and } \\boxed{-2}".
_BETWEEN_BOXES = re.compile(
    r"(?:[\s$]|\\[()\[\],;]|\\q?quad)*(?:,|and|or|\\text\s*\{\s*,?\s*(?:and|or)\s*\})"
    r"(?:[\s$]|\\[()\[\],;]|\\q?quad|and|or)*"
)


def boxed_answers(text: str) -> list[str]:
    """The answers in complete, non-empty ``\\boxed{...}``, in order.

    Boxes joined only by a comma, "and", or "or" are one answer, and are given as a list: "1, -2".
    """
    found: list[str] = []
    previous_end = None
    start = text.find(_BOX)
    while start >= 0:
        begin = start + len(_BOX)
        end = _closing_brace(text, begin)
        if end is not None and text[begin:end].strip():
            content = text[begin:end].strip()
            if previous_end is not None and _BETWEEN_BOXES.fullmatch(text, previous_end, start):
                found[-1] += ", " + content
            else:
                found.append(content)
            previous_end = end + 1
        start = text.find(_BOX, begin)
    return found


def _closing_brace(text: str, begin: int) -> int | None:
    depth, i = 1, begin
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2  # an escaped character, such as \{, opens or closes nothing
            continue
        depth += (c == "{") - (c == "}")
        if depth == 0:
            return i
        i += 1
    return None


def _phrased_answers(text: str) -> list[str]:
    found = []
    for m in _STATED.finditer(text):
        answer = next(g for g in m.groups() if g is not None)
        if m.group("plain"):
            key = _key_part(answer)
            if key is None and _CLAUSE.match(answer):
                continue
            answer = key or answer.replace("**", "")
        if answer.strip() and _BOX not in answer:
            found.append(answer.strip())
    return found


def _key_part(sentence: str) -> str | None:
    """The answer within a sentence such as "She needs **20 cups** of feed".

    That is its last math or bold span, or its only number. None if there is neither, or if the
    sentence is too short to have words around the answer.
    """
    spans = [next(g for g in m.groups() if g is not None) for m in _SPAN.finditer(sentence)]
    if spans:
        return spans[-1].strip()
    numbers = _NUMBER.findall(sentence)
    words = re.findall(r"[A-Za-z]{2,}", sentence)
    return numbers[0] if len(numbers) == 1 and len(words) >= 3 else None


def _conclusion(text: str) -> str | None:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    return _key_part(re.split(r"(?<=[.!?])\s+", lines[-1].strip())[-1])


def given_answers(text: str) -> list[str]:
    """Every answer the text gives: the boxed ones, then those in "the answer is X"."""
    return boxed_answers(text) + _phrased_answers(text)


def extract_answer(text: str, *, conclusion: bool = False) -> Answer:
    """The last box, or without one the last "the answer is X".

    With ``conclusion``, for a finished text of math, a text with neither gives the answer in its
    last sentence: the last math or bold span, or the only number.
    """
    for method, answers in (("boxed", boxed_answers(text)), ("stated", _phrased_answers(text))):
        if answers:
            return Answer(answers[-1], method)
    concluded = _conclusion(text) if conclusion else None
    return Answer(concluded, "concluded" if concluded else None)


def is_correct(gold: str, answer: str, *, choices: Mapping[str, str] | None = None) -> bool:
    """Whether ``answer`` equals ``gold``; with ``choices``, ``gold`` is the correct letter.

    Raises ``GradingError`` if math-verify fails or times out, so that this is never silently
    counted as a wrong answer.
    """
    if choices is not None:
        return _choice(answer, choices) == gold
    return _same_math(gold, answer)


class GradingError(RuntimeError):
    """math-verify could not compare an answer with the gold answer."""


_WRAPPERS = re.compile(r"\\(?:text|textbf|mathbf|mathrm|boldsymbol)\s*\{([^{}]*)\}")
# The letter itself must be upper case: the "a" of "a proton" picks nothing. After it may come the
# choice's text ("B. blue") or a reason ("B because ..."), but no second letter ("B or C").
_LETTER = re.compile(
    r"(?:(?:[Oo]ption|[Cc]hoice)\s+)?\(?([A-Z])\)?\s*"
    r"(?![.:),\s]*(?:(?:or|and|/|&)\s*)?\(?[A-Z]\)?(?:\W|$))"
    r"(?:(?<=\))|[.:,]|(?:because|since|as|which)\b|$).*",
    re.DOTALL,
)


def _choice(answer: str, choices: Mapping[str, str]) -> str | None:
    """The letter an answer picks, by letter ("(B)", "B. text") or by the choice's own text."""
    text = _WRAPPERS.sub(r"\1", answer).replace("**", "").strip()
    if text in choices:
        return text
    by_text = [k for k, v in choices.items() if _squash(v) == _squash(text)]
    if len(by_text) == 1:
        return by_text[0]
    m = _LETTER.fullmatch(text)
    return m.group(1) if m and m.group(1) in choices else None


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).rstrip(".")


_BASE = re.compile(r"^\s*[0-9A-Za-z]+_\{?(\d+)\}?\s*$")


_COLUMN = re.compile(r"\s*\\begin\{([pb]matrix)\}([^&]*?)(?:\\\\\s*)?\\end\{\1\}\s*")
_COORDINATES = re.compile(r"\s*(?:\\left)?\s*\((.*)\)\s*", re.DOTALL)


def _as_coordinates(vector: str, other: str) -> str:
    """A column vector as "(a, b, c)" if ``other`` is written that way, or else unchanged."""
    column = _COLUMN.fullmatch(vector)
    if not column or not _COORDINATES.fullmatch(other):
        return vector
    entries = column.group(2).split("\\\\")
    return f"({', '.join(entry.strip() for entry in entries)})"


def _same_math(gold: str, answer: str) -> bool:
    from math_verify import verify
    from math_verify.errors import TimeoutException

    # math-verify drops a number's base, so 4210_5 would equal 4210_6. An answer without a base
    # is accepted: the question names it.
    bases = _BASE.match(gold), _BASE.match(answer)
    if all(bases) and bases[0].group(1) != bases[1].group(1):
        return False
    gold, answer = _as_coordinates(gold, answer), _as_coordinates(answer, gold)
    try:
        return verify(_parse(gold), _parse(answer), raise_on_error=True)
    except (Exception, TimeoutException) as e:  # TimeoutException is not an Exception
        raise GradingError(f"{type(e).__name__}: {e}") from e


# "18 dollars" without \text{}, where math-verify would multiply 18 by the letters.
_SCALES = {"hundred": 2, "thousand": 3, "million": 6, "billion": 9, "trillion": 12}
_SCALED = re.compile(rf"(-?[\d.,]*\d)\s*(?:\\text\s*\{{)?\s*({'|'.join(_SCALES)})\b.*")
_THIN_THOUSANDS = re.compile(r"(?<=\d)(?:\\[,;:! ]|\{,\}|~)+(?=\d{3}(?!\d))")
_PLAIN_UNIT = re.compile(r"(-?[\d.,/]*\d)\s+[A-Za-z]{3,}(?:\s+[A-Za-z]+)*")


def _parse(expression: str) -> list:
    from math_verify import LatexExtractionConfig, parse

    # A currency sign or a final full stop makes math-verify read the whole answer as text.
    clean = expression.replace("\\$", "").replace("$", "").strip().rstrip(".")
    clean = _THIN_THOUSANDS.sub("", clean)
    if m := _SCALED.fullmatch(clean):
        clean = rf"{m.group(1)} \times 10^{{{_SCALES[m.group(2)]}}}"
    elif m := _PLAIN_UNIT.fullmatch(clean):
        clean = m.group(1)
    return parse(
        f"{_BOX}{clean}}}",
        extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
        raise_on_error=True,
    )


def mentions(gold: str, text: str) -> bool:
    """Whether the gold answer occurs anywhere in ``text``, as a string in a common spelling.

    A loose test: a short answer such as "2" occurs in most reasoning by chance, and an
    equivalent expression spelled in another way is missed.
    """
    needle = _spelling(gold)
    if not needle:
        return False
    # Not inside a longer number or word, a fraction, an exponent, or a negative number; the minus
    # of a subtraction follows a number, a name, or a bracket.
    before = after = ""
    if needle[0].isalnum():
        before = r"(?<![0-9A-Za-z/^_])(?<!\d\.)(?<!(?<![0-9A-Za-z)\]}])[-−])"
    if needle[-1].isalnum():
        after = r"(?![0-9A-Za-z/^_])(?!\.\d)"
    return re.search(before + re.escape(needle) + after, _spelling(text)) is not None


_SPELLINGS = [
    (re.compile(r"\\(?:left|right|displaystyle|[!,;:$])"), ""),
    (re.compile(r"\\(?:text|textbf|mathbf|mathrm|mbox)\s*\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\[dt]frac"), r"\\frac"),
    (re.compile(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}"), r"\1/\2"),
    (re.compile(r"\\frac\s*(\w)\s*(\w)"), r"\1/\2"),
    (re.compile(r"\\sqrt\s*\{(\w+)\}"), r"√\1"),
    (re.compile(r"\\sqrt\s*(\w)"), r"√\1"),
    (re.compile(r"\\pi(?![A-Za-z])"), "π"),
    (re.compile(r"\\infty(?![A-Za-z])"), "∞"),
    (re.compile(r"\^\s*\{?\\circ\}?|°|\\?%|\$"), ""),
    (re.compile(r"_\{(\w+)\}"), r"_\1"),
    (re.compile(r"(?<=\d),(?=\d{3}(?!\d))"), ""),  # thousands
    # Spaces only separate words and numbers; anywhere else they mean nothing.
    (re.compile(r"\s+"), " "),
    (re.compile(r"(?<![0-9A-Za-z.]) | (?![0-9A-Za-z])"), ""),
]


def _spelling(text: str) -> str:
    for pattern, replacement in _SPELLINGS:
        text = pattern.sub(replacement, text)
    return text.strip()
