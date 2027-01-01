"""Strings to token-ID patterns (ADR-0006), on a tokenizer trained in-process."""

import pytest

pytest.importorskip("transformers")

from tiny_tokenizer import tiny_tokenizer  # noqa: E402

from edgeexit.runspec.config import Cue  # noqa: E402
from edgeexit.runspec.patterns import (  # noqa: E402
    TokenTable,
    brace_tokens,
    cue_patterns,
    string_alternatives,
    tokens_containing,
)


@pytest.fixture(scope="module")
def plain():
    return tiny_tokenizer(think_special=False)


@pytest.fixture(scope="module")
def special():
    return tiny_tokenizer(think_special=True)


def decode_all(tok, seqs):
    return [tok.decode(s) for s in seqs]


def test_a_special_token_has_one_tokenization(special):
    assert string_alternatives(special, "</think>") == [[special.convert_tokens_to_ids("</think>")]]


def test_plain_text_lists_every_tokenization_found_in_context(plain):
    alts = string_alternatives(plain, "</think>")
    # The standalone tokenization comes first.
    assert alts[0] == plain.encode("</think>", add_special_tokens=False)
    assert len(alts) == len({tuple(a) for a in alts})
    # Every alternative covers the string, possibly with neighbouring characters merged in.
    assert all("</think>" in text for text in decode_all(plain, alts))
    # It also finds the tokenization inside real text, e.g. "\n</think>\n\n".
    in_text = plain("4.\n</think>\n\nThe", add_special_tokens=False)["input_ids"]
    assert any(in_text[i : i + len(a)] == a for a in alts for i in range(len(in_text) - len(a) + 1))


def test_tokens_containing_scans_the_vocabulary_without_special_tokens(plain):
    table = TokenTable.of(plain)
    ids = tokens_containing(table, "\n\n")
    assert ids and all("\n\n" in table.texts[i] for i in ids)
    assert plain.convert_tokens_to_ids("<|end|>") not in ids
    assert ids == sorted(ids)


def test_word_cue_matches_case_spacing_and_trailing_punctuation(plain):
    table = TokenTable.of(plain)
    seqs = cue_patterns(plain, table, Cue("wait", "wait", "word", case_sensitive=False))
    singles = {table.texts[s[0]] for s in seqs if len(s) == 1}
    assert singles and all(t.strip().rstrip(",.;:!?").lower() == "wait" for t in singles)
    assert {"Wait", "wait"} & {t.strip().rstrip(",.;:!?") for t in singles}


def test_case_sensitive_substring_cue(plain):
    table = TokenTable.of(plain)
    seqs = cue_patterns(plain, table, Cue("Wait", "Wait", "substring", case_sensitive=True))
    texts = decode_all(plain, seqs)
    assert texts and all("Wait" in t for t in texts)


def test_multi_token_cues_are_listed_as_sequences(plain):
    table = TokenTable.of(plain)
    seqs = cue_patterns(plain, table, Cue("make sure", "make sure", "word", case_sensitive=False))
    assert any(len(s) > 1 for s in seqs)
    assert all("make sure" in t.lower() for t in decode_all(plain, seqs))


@pytest.mark.parametrize(
    ("text", "row"),
    [
        ("x", None),
        ("{", (0, 1, None)),
        ("}", (-1, -1, None)),
        ("}}\n", (-2, -2, None)),
        ("}{", (-1, 0, None)),
        (")}", (-1, -1, 1)),  # The answer's own ")" must not be lost with the brace.
        ("{}", (0, 0, None)),
        ("}$.", (-1, -1, None)),
        ("}$}", (-2, -2, 1)),
    ],
)
def test_brace_tokens_tell_where_a_box_closes(text, row):
    want = [] if row is None else [[1, *row]]
    assert brace_tokens(TokenTable([None, text])) == want


def test_closing_tokens_that_hold_the_same_text_are_kept_as_one():
    rows = brace_tokens(TokenTable([")}.", "]}", ")}", ")}\n", "}."]))
    assert [r[3] for r in rows] == [0, 1, 0, 0, None]
