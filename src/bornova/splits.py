"""Writer-disjoint splits and leakage checks.

Rule: a writer's handwriting appears in exactly ONE split. If the same person's
writing is in train and test, the test score measures memorized handwriting
style, not generalization, and the results look better than they are.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterable

from .text import normalize


def assign_splits(writer_ids: Iterable[str], val: float = 0.1, test: float = 0.1, seed: int = 42) -> dict[str, str]:
    """Map each writer to 'train', 'val' or 'test'. Same seed -> same result."""
    writers = sorted(set(writer_ids))
    random.Random(seed).shuffle(writers)
    n_test = max(1, round(len(writers) * test)) if test > 0 else 0
    n_val = max(1, round(len(writers) * val)) if val > 0 else 0
    if n_test + n_val >= len(writers):
        raise ValueError(f"only {len(writers)} writers: too few for val={val}, test={test}")
    split = {}
    for i, w in enumerate(writers):
        split[w] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split


def writer_overlap(rows: Iterable[dict]) -> dict[str, set[str]]:
    """Writers that appear in more than one split ({} means OK)."""
    seen = defaultdict(set)
    for r in rows:
        seen[r["writer_id"]].add(r["split"])
    return {w: s for w, s in seen.items() if len(s) > 1}


def sentence_leaks(test_sentences: Iterable[str], training_texts: Iterable[str]) -> set[str]:
    """Held-out test sentences that also appear (normalized) in training text."""
    test_set = {normalize(s) for s in test_sentences}
    return {normalize(t) for t in training_texts} & test_set
