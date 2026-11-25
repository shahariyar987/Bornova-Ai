"""Find lexicon words in recognized text (first step of Stage 2).

A token matches when it equals a lemma, or a lemma + one of its listed
suffixes (so কলের matches কল if "ের" is in কল's suffix list). Matching whole
tokens only means মতামত does NOT match মত unless you list "ামত" as a suffix.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..lexicon import Entry
from ..text import normalize

# Bangla block + ZWNJ/ZWJ; anything else (spaces, punctuation, ।) separates tokens
TOKEN = re.compile(r"[ঀ-৿‌‍]+")


@dataclass
class Hit:
    lemma: str
    surface: str
    start: int  # character offsets in the normalized text
    end: int


class Detector:
    def __init__(self, lexicon: dict[str, Entry]):
        self.forms: dict[str, str] = {}
        for lemma, entry in lexicon.items():
            for form in [lemma] + [lemma + suf for suf in entry.suffixes]:
                if form in self.forms and self.forms[form] != lemma:
                    raise ValueError(f"surface form {form} belongs to two lemmas")
                self.forms[form] = lemma

    def find(self, text: str) -> list[Hit]:
        text = normalize(text)
        return [
            Hit(self.forms[m.group()], m.group(), m.start(), m.end())
            for m in TOKEN.finditer(text)
            if m.group() in self.forms
        ]
