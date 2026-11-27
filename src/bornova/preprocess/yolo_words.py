"""YOLOv8 word detector for line crops, and the page -> line -> word pipeline."""
from __future__ import annotations

import numpy as np

from .segment import box_iou
from .words import Box, lift_boxes, pad_aspect


class YoloWordDetector:
    """Settings chosen on val: imgsz 1024, conf 0.35, pad short lines to aspect >= 18."""

    def __init__(self, weights: str, imgsz: int = 1024, conf: float = 0.35, min_ar: float = 18, device=None):
        from ultralytics import YOLO  # lazy: rest of the package works without ultralytics
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.min_ar, self.device = imgsz, conf, min_ar, device

    def detect_batch(self, lines: list[np.ndarray], batch: int = 32) -> list[list[Box]]:
        """Word boxes for many line crops, each list sorted left to right."""
        out = []
        for i in range(0, len(lines), batch):
            chunk = lines[i:i + batch]
            res = self.model.predict([pad_aspect(l, self.min_ar) for l in chunk], imgsz=self.imgsz,
                                     conf=self.conf, verbose=False, device=self.device)
            for r, l in zip(res, chunk):
                W = l.shape[1]
                B = r.boxes.xyxy.cpu().numpy().round().astype(int)
                out.append(sorted([(int(a), int(b), int(min(c, W - 1)), int(d)) for a, b, c, d in B if a < W],
                                  key=lambda t: t[0]))
        return out

    def detect(self, line: np.ndarray) -> list[Box]:
        """Word boxes inside one line crop, left to right."""
        return self.detect_batch([line])[0]


def _overlap_small(a: Box, b: Box) -> float:
    """Intersection divided by the smaller box's area."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / max(1, small)


def dedupe_words(words: list[dict], thr: float = 0.6) -> list[dict]:
    """A word seen in two neighbouring line crops is kept only in the line whose centre-line is nearest."""
    def dist(w):
        lb, b = w["line_box"], w["box"]
        return abs((b[1] + b[3]) / 2 - (lb[1] + lb[3]) / 2)
    drop = set()
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            a, b = words[i], words[j]
            if a["line_idx"] == b["line_idx"] or i in drop or j in drop: continue
            if _overlap_small(a["box"], b["box"]) >= thr:
                drop.add(i if dist(a) > dist(b) else j)
    kept = [w for k, w in enumerate(words) if k not in drop]
    for li in {w["line_idx"] for w in kept}:                      # word_idx আবার বাঁ→ডান
        for wi, w in enumerate(sorted([w for w in kept if w["line_idx"] == li], key=lambda w: w["box"][0])):
            w["word_idx"] = wi
    return sorted(kept, key=lambda w: (w["line_idx"], w["word_idx"]))


def segment_page(page: np.ndarray, line_det, word_det: YoloWordDetector, pad: int = 4,
                 dedupe: bool = True) -> list[dict]:
    """Page -> lines (reading order) -> words (left to right), boxes in page coordinates."""
    H, W = page.shape[:2]
    crops, lbs = [], []
    for x1, y1, x2, y2 in line_det.detect(page):
        lb = (max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad))
        crops.append(page[lb[1]:lb[3], lb[0]:lb[2]]); lbs.append(lb)
    words = word_det.detect_batch(crops) if crops else []
    out = []
    for li, (lb, ws) in enumerate(zip(lbs, words)):
        for wi, box in enumerate(lift_boxes(ws, lb)):
            out.append({"line_idx": li, "word_idx": wi, "box": box, "line_box": lb})
    return dedupe_words(out) if dedupe else out


def segment_document(page: np.ndarray, line_det, word_det: YoloWordDetector, min_deg: float = 1.0) -> dict:
    """Full Stage-1 segmentation: straighten page (only if skew >= min_deg), then lines -> words, de-duplicated.

    Returns {"page": straightened page, "angle": degrees applied, "words": [...]} with word boxes in the
    straightened page's coordinates, ordered by line then left to right.
    """
    from .robust import deskew, rot
    angle = deskew(page)
    if abs(angle) >= min_deg:
        page, _ = rot(page, angle)
    else:
        angle = 0.0
    return {"page": page, "angle": angle, "words": segment_page(page, line_det, word_det)}


def crop_words(page: np.ndarray, words: list[dict], pad: int = 2) -> list[np.ndarray]:
    """Cut each word image out of the page (same order as words), ready for the HTR model."""
    H, W = page.shape[:2]
    out = []
    for w in words:
        x1, y1, x2, y2 = w["box"]
        out.append(page[max(0, y1 - pad):min(H, y2 + pad + 1), max(0, x1 - pad):min(W, x2 + pad + 1)])
    return out
