"""Learned line detector: YOLOv8 trained on BN-HTRd page images.

Main line segmenter of BornovaAI. segment.py (projection profile) is the
baseline it is compared with.

Weights are NOT in git (22 MB). Current best model, in the team Drive:
    FYDP/04_Runs/yolo_lines/v8s_e60/weights/best.pt
BN-HTRd val (writer-disjoint, 74 pages): F1 0.998 @ IoU 0.5, 0.946 @ IoU 0.7.

    from bornova.preprocess.yolo_lines import YoloLineDetector
    det = YoloLineDetector("/content/drive/MyDrive/FYDP/04_Runs/yolo_lines/v8s_e60/weights/best.pt")
    boxes = det.detect(page)          # [(x1, y1, x2, y2), ...] top to bottom
    lines = det.crop(page)            # list of line images, same order

Needs `pip install ultralytics` (AGPL-3.0 licence: fine for research; a
commercial product would need an Ultralytics licence).
"""
from __future__ import annotations

import numpy as np

Box = tuple[int, int, int, int]


def reading_order(boxes: list[Box]) -> list[Box]:
    """Sort line boxes top to bottom by their vertical centre."""
    return sorted(boxes, key=lambda b: ((b[1] + b[3]) / 2, b[0]))


def clip_box(b: Box, width: int, height: int) -> Box:
    x1, y1, x2, y2 = b
    return (max(0, min(x1, width)), max(0, min(y1, height)), max(0, min(x2, width)), max(0, min(y2, height)))


class YoloLineDetector:
    def __init__(self, weights: str, imgsz: int = 1024, conf: float = 0.25, device: str | None = None):
        from ultralytics import YOLO  # imported here so the rest of bornova works without ultralytics

        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def detect(self, page: np.ndarray) -> list[Box]:
        """page: BGR or grayscale image (OpenCV). Returns line boxes in reading order."""
        if page.ndim == 2:
            page = np.stack([page] * 3, axis=-1)
        h, w = page.shape[:2]
        res = self.model.predict(page, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        boxes = [clip_box(tuple(int(round(v)) for v in b), w, h) for b in res.boxes.xyxy.cpu().numpy()]
        return reading_order([b for b in boxes if b[2] > b[0] and b[3] > b[1]])

    def crop(self, page: np.ndarray, pad: int = 4) -> list[np.ndarray]:
        """Cut each detected line out of the page, with a few pixels of padding."""
        h, w = page.shape[:2]
        out = []
        for x1, y1, x2, y2 in self.detect(page):
            out.append(page[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)])
        return out
