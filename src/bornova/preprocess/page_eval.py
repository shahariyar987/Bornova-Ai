"""Page-level evaluation helpers (Stage 1 segmentation v2): word detection counts and reading order.

All counting functions return numpy arrays [tp, fp, fn] so pages can be summed.
"""
from __future__ import annotations

import numpy as np

from .segment import box_iou


def _centre_in(a, b):
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def iou_counts(pred, gold, thr: float = 0.5):
    """One-to-one matching, highest IoU first; a pair counts when IoU >= thr."""
    pairs = sorted(((box_iou(p, g), a, b) for a, p in enumerate(pred) for b, g in enumerate(gold)),
                   reverse=True)
    up, ug, tp = set(), set(), 0
    for v, a, b in pairs:
        if v < thr:
            break
        if a not in up and b not in ug:
            up.add(a); ug.add(b); tp += 1
    return np.array([tp, len(pred) - tp, len(gold) - tp])


def centre_counts(pred, gold):
    """One-to-one centre match: each box's centre lies inside the other box."""
    used, tp = set(), 0
    for p in pred:
        for j, g in enumerate(gold):
            if j not in used and _centre_in(p, g) and _centre_in(g, p):
                used.add(j); tp += 1
                break
    return np.array([tp, len(pred) - tp, len(gold) - tp])


def match_pairs(pred, gold, thr: float = 0.5):
    """Same matching as iou_counts, returned as {pred_index: gold_index}."""
    pairs = sorted(((box_iou(p, g), a, b) for a, p in enumerate(pred) for b, g in enumerate(gold)),
                   reverse=True)
    m, ug = {}, set()
    for v, a, b in pairs:
        if v < thr:
            break
        if a not in m and b not in ug:
            m[a] = b; ug.add(b)
    return m


def drop_struck(pred, struck):
    """BanglaWriting protocol: predictions centred on a struck-out ('*') box are ignored."""
    return [p for p in pred if not any(_centre_in(p, s) for s in struck)]


def prf_counts(c):
    """Precision, recall and F1 from [tp, fp, fn]."""
    tp, fp, fn = (float(v) for v in c)
    p, r = tp / max(tp + fp, 1.0), tp / max(tp + fn, 1.0)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def pair_f1(pred_lines, gold_line, gold_pos):
    """Reading-order adjacency: a predicted consecutive pair (a, b) is correct when both
    words are in the same gold line and b directly follows a there."""
    by_line = {}
    for k, (l, p) in enumerate(zip(gold_line, gold_pos)):
        by_line.setdefault(l, []).append((p, k))
    gold_pairs = set()
    for items in by_line.values():
        items.sort()
        gold_pairs |= {(items[i][1], items[i + 1][1]) for i in range(len(items) - 1)}
    pred_pairs = {(L[i], L[i + 1]) for L in pred_lines for i in range(len(L) - 1)}
    tp = len(gold_pairs & pred_pairs)
    p, r = tp / max(len(pred_pairs), 1), tp / max(len(gold_pairs), 1)
    return {'tp': tp, 'pred': len(pred_pairs), 'gold': len(gold_pairs),
            'P': p, 'R': r, 'F1': 2 * p * r / max(p + r, 1e-9)}
