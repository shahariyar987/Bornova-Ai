"""The ONE text-normalization function for the whole project.

Every label, every model output and every lexicon lookup must pass through
`normalize()`. If two parts of the pipeline normalize differently, words that
look identical on screen will not match, and results silently go wrong.

Notes on Bangla Unicode:
- NFC turns the precomposed letters য় (U+09DF), ড় (U+09DC) and ঢ় (U+09DD)
  into base letter + nukta (U+09BC). That is expected: after normalize(), both
  spellings become the same byte sequence, which is all we need.
- ZWJ (U+200D) and ZWNJ (U+200C) can change how a conjunct is drawn
  (for example র‍্য), so they are kept by default.
"""
from __future__ import annotations

import re
import unicodedata

_REMOVE = {
    "​": "",  # zero-width space
    "﻿": "",  # byte-order mark
    " ": " ",  # non-breaking space -> normal space
}
_DANDA_LOOKALIKES = {"|": "।"}  # ASCII pipe typed instead of দাঁড়ি (।)
_SPACES = re.compile(r"\s+")


def normalize(text: str, keep_zw_joiners: bool = True) -> str:
    """Return a canonical form of a Bangla string."""
    text = unicodedata.normalize("NFC", text)
    for old, new in {**_REMOVE, **_DANDA_LOOKALIKES}.items():
        text = text.replace(old, new)
    if not keep_zw_joiners:
        text = text.replace("‌", "").replace("‍", "")
    return _SPACES.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Split on । ? ! and newlines, keeping the end mark with its sentence."""
    parts = re.split(r"(?<=[।?!])\s+|\n+", normalize(text))
    return [p for p in (s.strip() for s in parts) if p]
