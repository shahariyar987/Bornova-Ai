"""YOLOv8 word detector for line crops, and the page -> line -> word pipeline."""
from __future__ import annotations

import numpy as np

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


def segment_page(page: np.ndarray, line_det, word_det: YoloWordDetector, pad: int = 4) -> list[dict]:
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
    return out
    
