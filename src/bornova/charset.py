"""Character set for the CTC model: text <-> integer IDs.

ID 0 is always the CTC "blank". Real characters start at 1.
The charset is built from the TRAINING labels and saved next to each model
checkpoint, so a model is always decoded with the charset it was trained on.

Unit = Unicode code point (default). Trying grapheme clusters instead is
experiment E2 in the plan; add a second mode here when you get to it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from .text import normalize

BLANK = 0


class Charset:
    def __init__(self, chars: Sequence[str]):
        self.chars = list(chars)
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}  # 0 = blank

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "Charset":
        found = set()
        for t in texts:
            found.update(normalize(t))
        return cls(sorted(found))

    def __len__(self) -> int:
        """Number of model outputs, including the blank."""
        return len(self.chars) + 1

    def encode(self, text: str) -> list[int]:
        text = normalize(text)
        unknown = sorted({c for c in text if c not in self.index})
        if unknown:
            names = ", ".join(f"{c!r} U+{ord(c):04X}" for c in unknown)
            raise KeyError(f"characters not in charset: {names}")
        return [self.index[c] for c in text]

    def decode(self, ids: Iterable[int]) -> str:
        """IDs -> text, ignoring blanks (no CTC collapsing)."""
        return "".join(self.chars[i - 1] for i in ids if i != BLANK)

    def ctc_greedy_decode(self, best_path: Iterable[int]) -> str:
        """Collapse repeats, then drop blanks: [5,5,0,5,7,7] -> ids [5,5,7]."""
        out, prev = [], None
        for i in best_path:
            if i != prev and i != BLANK:
                out.append(i)
            prev = i
        return self.decode(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"chars": self.chars}, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Charset":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["chars"])
