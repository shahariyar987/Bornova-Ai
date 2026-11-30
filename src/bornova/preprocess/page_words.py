"""Page-level word detection (Stage 1 segmentation v2): one detector pass over the whole page instead of
line detection followed by word detection inside line crops.

Defaults are the configuration chosen on the validation split (BN-HTRd val + BanglaWriting
val, 112 pages): two-scale detection for very large handwriting plus removal of duplicate
fragments. The other clean-up rules (empty boxes, border boxes) are available but off by
default, because on BanglaWriting val they deleted real punctuation (recall 0.966 -> 0.920).
"""
from __future__ import annotations

import numpy as np

from .layout import whiten


def _gray(page):
    import cv2
    return cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) if page.ndim == 3 else page


def clean_boxes(page, boxes, contain: float | None = 0.6, frag_min: float = 0.15,
                min_ink: float | None = None, edge: float | None = None, edge_h: float = 0.6):
    """Return the indices of the boxes to keep. Pass None to switch a rule off.

    contain : a box lying at least `contain` inside a larger box, and at least `frag_min`
              of that box's area, is a duplicate fragment of the same word. Punctuation
              next to a word is much smaller than `frag_min` and is kept.
    min_ink : drop boxes whose dark-pixel fraction (after background flattening) is lower.
    edge    : drop boxes shorter than `edge_h` x median height that touch the image border
              (within `edge` of its size).
    """
    B = np.asarray(boxes, float).reshape(-1, 4)
    n = len(B)
    if n == 0:
        return []
    H, W = page.shape[:2]
    area = np.maximum((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]), 1.0)
    hmed = float(np.median(B[:, 3] - B[:, 1]))
    keep = np.ones(n, bool)
    if contain is not None:
        order = np.argsort(-area, kind='stable')
        for a_i, i in enumerate(order):
            if not keep[i]:
                continue
            for j in order[a_i + 1:]:
                if not keep[j] or area[j] < frag_min * area[i]:
                    continue
                iw = min(B[i, 2], B[j, 2]) - max(B[i, 0], B[j, 0])
                ih = min(B[i, 3], B[j, 3]) - max(B[i, 1], B[j, 1])
                if iw > 0 and ih > 0 and iw * ih >= contain * area[j]:
                    keep[j] = False
    if min_ink is None and edge is None:
        return [int(i) for i in np.where(keep)[0]]
    g = _gray(page)
    for i in np.where(keep)[0]:
        x1, y1, x2, y2 = [int(round(v)) for v in B[i]]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        if x2 - x1 < 2 or y2 - y1 < 2:
            keep[i] = False
            continue
        if min_ink is not None and (whiten(g[y1:y2, x1:x2]) < 128).mean() < min_ink:
            keep[i] = False
            continue
        if edge is not None:
            on_edge = x1 <= edge * W or y1 <= edge * H or x2 >= (1 - edge) * W or y2 >= (1 - edge) * H
            if on_edge and (y2 - y1) < edge_h * hmed:
                keep[i] = False
    return [int(i) for i in np.where(keep)[0]]


def _predict(det, img, imgsz, conf, word_class=None):
    """word_class=None: every box (one-class detector). word_class=0: two-class detector
    (0 word, 1 struck); NMS runs across classes, so a struck-out word suppresses a word box on the
    same ink, and only class-0 boxes are returned."""
    kw = {'agnostic_nms': True} if word_class is not None else {}
    r = det.predict(img, imgsz=imgsz, conf=conf, max_det=1000, verbose=False, **kw)[0]
    P, S = r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy().reshape(-1)
    if word_class is not None:
        k = r.boxes.cls.cpu().numpy().reshape(-1) == word_class
        P, S = P[k], S[k]
    return P, S


def detect_words(det, page, imgsz: int = 1280, conf: float = 0.35, big: float = 0.10,
                 zoom: float = 2.0, multi: bool = True, contain: float | None = 0.6,
                 min_ink: float | None = None, edge: float | None = None, word_class: int | None = None):
    """Detect word boxes on a whole (upright) page.

    Very large handwriting: if the median height of the taller half of the boxes exceeds
    `big` x page height, the page is also detected on a `zoom` x larger paper-coloured
    canvas (words then appear at the scale seen in training). With multi=True both scales
    are united and fragments removed; with multi=False the zoomed result replaces the first.
    Finally clean_boxes(contain, min_ink, edge) is applied.
    word_class: None for the one-class detector (round 1); 0 for the round-2 detector, whose
    class 1 marks struck-out words that must not be returned.

    Returns (boxes Nx4 float array in page coordinates, info dict with 'zoomed' and 'n').
    """
    P, S = _predict(det, page, imgsz, conf, word_class)
    info = {'zoomed': False}
    H, W = page.shape[:2]
    if len(P):
        hs = np.sort(P[:, 3] - P[:, 1])
        tall = float(np.median(hs[len(hs) // 2:]))
        if tall > big * H:
            col = tuple(float(v) for v in np.median(page.reshape(-1, page.shape[2] if page.ndim == 3 else 1), 0))
            CH, CW = int(H * zoom), int(W * zoom)
            y0, x0 = (CH - H) // 2, (CW - W) // 2
            canvas = np.empty((CH, CW) + page.shape[2:], page.dtype)
            canvas[:] = col if page.ndim == 3 else col[0]
            canvas[y0:y0 + H, x0:x0 + W] = page
            P2, S2 = _predict(det, canvas, imgsz, conf, word_class)
            if len(P2):
                P2 = P2 - np.array([x0, y0, x0, y0], float)
                P2[:, [0, 2]] = P2[:, [0, 2]].clip(0, W)
                P2[:, [1, 3]] = P2[:, [1, 3]].clip(0, H)
                if multi:
                    P, S = np.vstack([P, P2]), np.concatenate([S, S2])
                    k = clean_boxes(page, P, contain=0.6)
                    P, S = P[k], S[k]
                else:
                    P, S = P2, S2
                info['zoomed'] = True
    if len(P) and (contain is not None or min_ink is not None or edge is not None):
        k = clean_boxes(page, P, contain=contain, min_ink=min_ink, edge=edge)
        P, S = P[k], S[k]
    info['n'] = int(len(P))
    return P, info
