"""Turn strings into token-ID patterns for the engine, which sees token IDs only (ADR-0006).

A string the model may *generate* (``</think>``, a cue word, ``\\boxed{``) can come out as
different token sequences depending on its neighbours, so it is listed as every alternative
tokenization we find. A string a method *inserts* is tokenized once, on its own, and those IDs
are what the engine appends.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from edgeexit.runspec.config import Cue

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

# Neighbours a generated string is tokenized between, to find the merges BPE makes at its edges.
_LEFT_CONTEXTS = ("", " ", "\n", "\n\n", ".", ".\n\n", ",", "x", "$", ")")
_RIGHT_CONTEXTS = ("", " ", "\n", "\n\n", ".", ",", "x", "}", "\n\nThe")
_TRAILING_PUNCTUATION = ",.;:!?"


@dataclass(frozen=True)
class TokenTable:
    """The decoded text of every ordinary token; special and added tokens map to None."""

    texts: list[str | None]

    @classmethod
    def of(cls, tok: PreTrainedTokenizerBase) -> TokenTable:
        n = len(tok)
        excluded = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
        decoded = tok.batch_decode([[i] for i in range(n)], clean_up_tokenization_spaces=False)
        return cls([None if i in excluded else t for i, t in enumerate(decoded)])


def encode(tok: PreTrainedTokenizerBase, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def string_alternatives(tok: PreTrainedTokenizerBase, text: str) -> list[list[int]]:
    """Every tokenization of ``text`` found between the contexts above, standalone first.

    Each alternative is the shortest run of tokens that covers ``text``; it may include
    neighbouring characters that BPE merged into its first or last token.
    """
    found = [encode(tok, text)]
    for left in _LEFT_CONTEXTS:
        for right in _RIGHT_CONTEXTS:
            enc = tok(left + text + right, add_special_tokens=False, return_offsets_mapping=True)
            start, end = len(left), len(left) + len(text)
            run = [
                i
                for i, (s, e) in zip(enc["input_ids"], enc["offset_mapping"], strict=True)
                if s < end and e > start
            ]
            if run not in found:
                found.append(run)
    return found


def tokens_containing(table: TokenTable, text: str) -> list[int]:
    """IDs of ordinary tokens whose decoded text contains ``text``."""
    return [i for i, t in enumerate(table.texts) if t is not None and text in t]


def brace_tokens(table: TokenTable) -> list[list[int | None]]:
    """How each ordinary token that holds a brace changes the brace depth: ``[id, low, net, keep]``.

    ``low`` is the lowest depth within the token, relative to the depth before it, and ``net`` the
    depth after it. So the token that closes a box is the first one with depth + low < 0, counting
    from inside the box. ``keep`` is null unless the token holds other text before its last
    closing brace, as ``)}`` does, so that the answer could lose text with it. Then it is the first
    token with the same text up to that brace, so that ``)}`` and ``)}.`` give the same answer.
    Every brace counts, escaped or not, as in the Dynasor code.
    """
    rows: list[list[int | None]] = []
    first: dict[str, int] = {}  # By the text up to the last closing brace.
    for i, text in enumerate(table.texts):
        if text is None or not ("{" in text or "}" in text):
            continue
        depth = low = 0
        for c in text:
            depth += (c == "{") - (c == "}")
            low = min(low, depth)
        before, close, _ = text.rpartition("}")
        keep = first.setdefault(before, i) if close and before.strip("{} \t\r\n") else None
        rows.append([i, low, depth, keep])
    return rows


def emitted_texts(tok: PreTrainedTokenizerBase, table: TokenTable) -> list[str]:
    """What each token adds to the decoded output: nothing for a special token."""
    added = {i: text for text, i in tok.get_added_vocab().items()}
    special = set(tok.all_special_ids)
    return [
        t if t is not None else "" if i in special else added[i] for i, t in enumerate(table.texts)
    ]


def stop_table(texts: Sequence[str], strings: Sequence[str]) -> dict[str, Any]:
    """How a decoder that sees only token IDs finds the first token that completes a stop string.

    It is in state 0 at the start. ``tokens`` holds one row per token, ``[id, next state from state
    0, from state 1, ...]``, where -1 means that one of ``strings`` has now occurred in the text.
    After a token without a row the state is 0. A state stands for the end of the text so far that
    could begin a stop string. ``texts`` holds the text of every token, by ID.
    """
    starts = {s[:n] for s in strings for n in range(len(s))}
    states = sorted(p for p in starts if not any(s in p for s in strings))  # "" is the first.
    index = {p: k for k, p in enumerate(states)}

    def step(state: str, text: str) -> int:
        seen = state + text
        if any(s in seen for s in strings):
            return -1
        return next(index[seen[n:]] for n in range(len(seen) + 1) if seen[n:] in index)

    rows = ([i, *(step(p, text) for p in states)] for i, text in enumerate(texts))
    return {"states": len(states), "tokens": [row for row in rows if any(row[1:])]}


def _normalize_word(token_text: str) -> str:
    return token_text.strip().rstrip(_TRAILING_PUNCTUATION)


def cue_patterns(tok: PreTrainedTokenizerBase, table: TokenTable, cue: Cue) -> list[list[int]]:
    """Token-ID sequences that spell ``cue``: matching single tokens, then multi-token spellings."""
    fold = (lambda s: s) if cue.case_sensitive else str.casefold
    want = fold(cue.text)
    if cue.match == "word":
        singles = [
            i
            for i, t in enumerate(table.texts)
            if t is not None and fold(_normalize_word(t)) == want
        ]
    else:
        singles = [i for i, t in enumerate(table.texts) if t is not None and want in fold(t)]
    patterns = [[i] for i in singles]
    spellings = [cue.text] if cue.case_sensitive else [cue.text, cue.text.capitalize()]
    for spelling in spellings:
        for variant in (spelling, " " + spelling):
            ids = encode(tok, variant)
            if len(ids) > 1 and ids not in patterns:
                patterns.append(ids)
    return patterns
