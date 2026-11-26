"""Baseline line segmentation with a horizontal projection profile.

Idea: add up the ink in every row of the page. Rows inside a text line have
a lot of ink, rows between lines have little. Lines = runs of 'inky' rows.

This is the simple baseline. Hand-written lines that slant or touch will
sometimes merge; a learned detector (YOLO) is the planned improvement, and
match_lines() below measures both the same way.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .page import binarize, clean_ink, to_gray

Box = tuple[int, int, int, int]  # x1, y1, x2, y2 (pixels, x2/y2 exclusive)


@dataclass
class SegParams:
    smooth: int = 15          # rows; moving-average window over the profile
    gap_ratio: float = 0.25   # a row is a gap if its ink < gap_ratio * typical line ink
    min_height: int = 15      # px; thinner runs are merged or dropped
    split_ratio: float = 1.8  # runs taller than this x median height get split
    margin: int = 6           # px of padding around each crop
    clean: bool = True        # remove page-edge blobs and long ruled lines first
    min_height_ratio: float = 0.4   # drop lines thinner than this x median line height
    min_width_ratio: float = 0.04   # drop lines narrower than this x page width
    min_density: float = 0.03       # drop boxes where less than 3% of pixels are ink


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[True, True, False, True] -> [(0, 2), (3, 4)]"""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def segment_lines(page: np.ndarray, p: SegParams = SegParams()) -> list[Box]:
    """Return one bounding box per text line, top to bottom."""
    ink = binarize(to_gray(page))
    if p.clean:
        ink = clean_ink(ink)
    H, W = ink.shape
    profile = (ink > 0).sum(axis=1).astype(float)
    k = max(1, p.smooth)
    smooth = np.convolve(profile, np.ones(k) / k, mode="same")
    if smooth.max() == 0:
        return []
    typical = np.percentile(smooth[smooth > 0], 75)
    runs = [(a, b) for a, b in _runs(smooth > p.gap_ratio * typical) if b - a >= p.min_height]
    if not runs:
        return []

    # split runs that are much taller than a normal line (two lines touching)
    med = float(np.median([b - a for a, b in runs]))
    out: list[tuple[int, int]] = []
    for a, b in runs:
        pieces = max(1, int(round((b - a) / med))) if (b - a) > p.split_ratio * med else 1
        if pieces == 1:
            out.append((a, b)); continue
        cuts = [a]
        for i in range(1, pieces):
            lo = a + int((b - a) * (i - 0.35) / pieces)
            hi = a + int((b - a) * (i + 0.35) / pieces)
            cuts.append(lo + int(np.argmin(smooth[lo:hi])))
        cuts.append(b)
        out += [(cuts[i], cuts[i + 1]) for i in range(pieces)]

    # tight box per run, then drop boxes that don't look like a text line
    tight = []
    for a, b in out:
        colsum = (ink[a:b] > 0).sum(axis=0)
        # ignore columns with a stray dot or two, so specks don't stretch the box
        cols = np.flatnonzero(colsum >= max(2, 0.02 * (b - a)))
        if len(cols) == 0:
            continue
        x1, x2 = int(cols[0]), int(cols[-1]) + 1
        density = float((ink[a:b, x1:x2] > 0).mean())
        tight.append((x1, a, x2, b, density))
    if not tight:
        return []
    med_h = float(np.median([b - a for _, a, _, b, _ in tight]))
    boxes = []
    for x1, a, x2, b, density in tight:
        if (b - a) < p.min_height_ratio * med_h or (x2 - x1) < p.min_width_ratio * W or density < p.min_density:
            continue
        boxes.append((max(0, x1 - p.margin), max(0, a - p.margin), min(W, x2 + p.margin), min(H, b + p.margin)))
    return boxes


def crop_lines(page: np.ndarray, boxes: list[Box]) -> list[np.ndarray]:
    return [page[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]


# ---------- ground truth and evaluation ----------

def read_yolo(label_path: str, width: int, height: int) -> list[Box]:
    """YOLO lines 'cls xc yc w h' (0-1) -> pixel boxes, sorted top to bottom."""
    boxes = []
    with open(label_path, encoding="utf-8") as f:
        for row in f:
            parts = row.split()
            if len(parts) != 5:
                continue
            _, xc, yc, w, h = map(float, parts)
            boxes.append((int((xc - w / 2) * width), int((yc - h / 2) * height),
                          int((xc + w / 2) * width), int((yc + h / 2) * height)))
    return sorted(boxes, key=lambda b: b[1])


def box_iou(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_lines(pred: list[Box], gold: list[Box], thr: float = 0.5) -> tuple[int, int, int]:
    """Greedy one-to-one matching by IoU. Returns (true_pos, false_pos, false_neg)."""
    pairs = sorted(((box_iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)), reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for iou, i, j in pairs:
        if iou < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); tp += 1
    return tp, len(pred) - tp, len(gold) - tp


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
