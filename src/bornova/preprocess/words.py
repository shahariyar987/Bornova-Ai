"""Word segmentation inside a line crop: gap baseline, padding, and evaluation helpers."""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .page import binarize, to_gray
from .segment import box_iou, match_lines, prf

Box = tuple[int, int, int, int]


def segment_words(line: np.ndarray, gap_ratio: float = 0.3, band_thr: float = 0.35,
                  inside: float = 0.4, min_ink: int = 30, pad: int = 2) -> list[Box]:
    """Gap baseline (v2): keep ink of the main text band, split where column gaps are wide."""
    ink = (binarize(to_gray(line)) > 0).astype(np.uint8)
    H, W = ink.shape
    k = max(3, H // 10)
    sm = np.convolve(ink.sum(1).astype(float), np.ones(k) / k, mode="same")
    peak = int(sm.argmax()); thr = band_thr * sm[peak]
    t = b = peak
    while t > 0 and sm[t - 1] > thr: t -= 1
    while b < H - 1 and sm[b + 1] > thr: b += 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep, heights = np.zeros(n, bool), []
    for i in range(1, n):
        y, h = st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_HEIGHT]
        if max(0, min(y + h - 1, b) - max(y, t) + 1) >= inside * h:
            keep[i] = True
            if st[i, cv2.CC_STAT_AREA] >= 20: heights.append(h)
    ink = keep[lab].astype(np.uint8)
    xs = np.flatnonzero(ink.any(0))
    if len(xs) == 0: return []
    min_gap = max(2, gap_ratio * (np.median(heights) if heights else b - t + 1))
    segs, start, prev = [], xs[0], xs[0]
    for c in xs[1:]:
        if c - prev - 1 >= min_gap: segs.append((start, prev)); start = c
        prev = c
    segs.append((start, prev))
    out = []
    for x1, x2 in segs:
        sub = ink[:, x1:x2 + 1]
        if sub.sum() < min_ink: continue
        ys = np.flatnonzero(sub.any(1))
        out.append((max(0, int(x1) - pad), max(0, int(ys[0]) - pad), min(W - 1, int(x2) + pad), min(H - 1, int(ys[-1]) + pad)))
    return out


def pad_aspect(im: np.ndarray, min_ar: float) -> np.ndarray:
    """Pad a short line on the right with its paper colour so width >= min_ar * height (keeps word scale)."""
    H, W = im.shape[:2]
    if not min_ar or W >= min_ar * H: return im
    out = np.empty((H, int(min_ar * H)) + im.shape[2:], im.dtype)
    flat = im.reshape(-1, im.shape[2]) if im.ndim == 3 else im.ravel()
    out[:] = np.median(flat, axis=0).astype(im.dtype)
    out[:, :W] = im
    return out


def lift_boxes(boxes: list[Box], line_box: Box) -> list[Box]:
    """Move boxes from line-crop coordinates to page coordinates."""
    ox, oy = line_box[0], line_box[1]
    return [(x1 + ox, y1 + oy, x2 + ox, y2 + oy) for x1, y1, x2, y2 in boxes]


def score(preds: list[list[Box]], golds: list[list[Box]], thr: float = 0.5) -> dict:
    tot = np.zeros(3, int)
    for p, g in zip(preds, golds): tot += np.array(match_lines(p, g, thr))
    return prf(*tot) | {"tp": int(tot[0]), "fp": int(tot[1]), "fn": int(tot[2])}


def _inside(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def word_errors(pred: list[Box], gold: list[Box], small_w: float) -> Counter:
    """Count merge / split / loose / miss / extra / extra_small errors for one line."""
    e = Counter(gold=len(gold))
    for p in pred:
        if sum(_inside(g, p) > 0.5 for g in gold) >= 2: e["merge"] += 1
    for g in gold:
        if sum(_inside(p, g) > 0.5 for p in pred) >= 2: e["split"] += 1
        best = max((box_iou(g, p) for p in pred), default=0)
        if best < 0.1: e["miss"] += 1
        elif 0.5 <= best < 0.7: e["loose"] += 1
    for p in pred:
        if max((box_iou(p, g) for g in gold), default=0) < 0.1:
            e["extra_small" if (p[2] - p[0]) < small_w else "extra"] += 1
    return e


def center_match(pred: list[Box], gold: list[Box]) -> tuple[int, int, int]:
    """Word counted correct if each box's centre lies inside the other (ignores box tightness)."""
    cin = lambda b, c: b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3]
    ctr = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    used, tp = set(), 0
    for g in gold:
        for j, p in enumerate(pred):
            if j not in used and cin(g, ctr(p)) and cin(p, ctr(g)):
                used.add(j); tp += 1; break
    return tp, len(pred) - tp, len(gold) - tp
