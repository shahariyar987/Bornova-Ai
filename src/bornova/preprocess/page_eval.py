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


# ---- detector round 2: what the totals hide ----
PUNCT = set('।॥,;:?!.-–—\'"‘’“”()[]/')


def is_punct(label: str) -> bool:
    """A gold box that holds only punctuation (BanglaWriting labels)."""
    t = label.replace('*', '').strip()
    return bool(t) and all(ch in PUNCT for ch in t)


def punct_found(pred, punct_gold, max_ratio: float = 4.0):
    """How many punctuation boxes got their own prediction: a predicted box whose centre lies in
    the mark and that is at most `max_ratio` times its area (not swallowed by a word box)."""
    found = 0
    for g in punct_gold:
        ga = max((g[2] - g[0]) * (g[3] - g[1]), 1.0)
        found += any(_centre_in(p, g) and (p[2] - p[0]) * (p[3] - p[1]) <= max_ratio * ga for p in pred)
    return np.array([found, len(punct_gold)])


def struck_hits(pred, struck):
    """How many fully struck-out words still got a word box centred on them."""
    return np.array([sum(any(_centre_in(p, s) for p in pred) for s in struck), len(struck)])


def cut_marks(gray, pred, gold, thr: float = 0.01, iou: float = 0.5):
    """For matched word pairs: does the predicted box leave ink of the gold word outside?
    Counts [pairs, top cut, bottom cut, side cut]. A side is cut when more than `thr` of the
    word's ink lies beyond the predicted edge (rephas/chandrabindu on top, u-kar/nukta at the
    bottom, i-kar on the left ...)."""
    import cv2
    out = np.zeros(4, int)
    for a, b in match_pairs(pred, gold, iou).items():
        g = [int(round(v)) for v in gold[b]]
        p = pred[a]
        crop = gray[max(g[1], 0):g[3], max(g[0], 0):g[2]]
        if crop.size < 20 or np.ptp(crop) < 30:
            continue
        thr_v, _ = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = crop <= thr_v                    # Otsu returns the dark level itself on two-tone crops
        tot = ink.sum()
        if tot == 0:
            continue
        y_top, y_bot = int(round(p[1])) - max(g[1], 0), int(round(p[3])) - max(g[1], 0)
        x_l, x_r = int(round(p[0])) - max(g[0], 0), int(round(p[2])) - max(g[0], 0)
        top = ink[:max(y_top, 0)].sum() / tot
        bot = ink[max(y_bot, 0):].sum() / tot
        side = (ink[:, :max(x_l, 0)].sum() + ink[:, max(x_r, 0):].sum()) / tot
        out += [1, top > thr, bot > thr, side > thr]
    return out
