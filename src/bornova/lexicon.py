"""Load and validate lexicon/lexicon.yaml (owner: Rubayet)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .text import normalize

WORD_TYPES = {"homograph", "homonym", "homophone"}


@dataclass
class Sense:
    id: str
    meaning_en: str
    ipa: str
    meaning_bn: str = ""
    pos: str = ""


@dataclass
class Entry:
    lemma: str
    type: str
    senses: list[Sense]
    suffixes: list[str] = field(default_factory=list)

    @property
    def ipa_differs(self) -> bool:
        """True when choosing the sense changes the pronunciation."""
        return len({s.ipa for s in self.senses}) > 1


def load_lexicon(path: str | Path) -> dict[str, Entry]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    lexicon: dict[str, Entry] = {}
    sense_ids: set[str] = set()
    for item in raw:
        lemma = normalize(item["lemma"])
        if lemma in lexicon:
            raise ValueError(f"duplicate lemma {lemma}")
        if item["type"] not in WORD_TYPES:
            raise ValueError(f"{lemma}: type must be one of {sorted(WORD_TYPES)}")
        senses = [Sense(**s) for s in item["senses"]]
        if len(senses) < 2:
            raise ValueError(f"{lemma}: needs at least 2 senses")
        for s in senses:
            if s.id in sense_ids:
                raise ValueError(f"duplicate sense id {s.id}")
            sense_ids.add(s.id)
        lexicon[lemma] = Entry(lemma, item["type"], senses, [normalize(x) for x in item.get("suffixes", [])])
    return lexicon
