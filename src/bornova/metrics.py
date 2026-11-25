"""Evaluation metrics. Pure Python so they run anywhere (laptop, Kaggle, CI).

CER and WER are computed at corpus level, the same way jiwer does it:
total edit operations divided by total reference length. Do NOT average
per-line CERs; short lines would then count as much as long ones.
"""
from __future__ import annotations

from typing import Sequence

from .text import normalize


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Levenshtein distance (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(
                prev[j] + 1,  # deletion
                cur[j - 1] + 1,  # insertion
                prev[j - 1] + (r != h),  # substitution or match
            )
        prev = cur
    return prev[-1]


def cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Character error rate over a corpus (Unicode code points)."""
    _check(refs, hyps)
    refs = [normalize(r) for r in refs]
    hyps = [normalize(h) for h in hyps]
    errors = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    total = sum(len(r) for r in refs)
    return errors / max(total, 1)


def wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Word error rate over a corpus (words split on whitespace)."""
    _check(refs, hyps)
    ref_words = [normalize(r).split() for r in refs]
    hyp_words = [normalize(h).split() for h in hyps]
    errors = sum(edit_distance(r, h) for r, h in zip(ref_words, hyp_words))
    total = sum(len(r) for r in ref_words)
    return errors / max(total, 1)


def accuracy(golds: Sequence, preds: Sequence) -> float:
    """Plain accuracy, e.g. sense accuracy or IPA accuracy for flagged words."""
    _check(golds, preds)
    return sum(g == p for g, p in zip(golds, preds)) / max(len(golds), 1)


def macro_f1(golds: Sequence, preds: Sequence) -> float:
    """Macro-averaged F1 over the labels that appear in golds."""
    _check(golds, preds)
    labels = sorted(set(golds))
    f1s = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(golds, preds))
        fp = sum(g != lab and p == lab for g, p in zip(golds, preds))
        fn = sum(g == lab and p != lab for g, p in zip(golds, preds))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / max(len(f1s), 1)


def _check(a: Sequence, b: Sequence) -> None:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} references vs {len(b)} predictions")
