"""Stage 1 segmentation v2: phone photo -> upright page -> words -> lines -> straight crops.

    image -> orientation (0/90/180/270) -> page-level word detection
          -> lines by mutual nearest neighbours (no page rotation; per-line and per-word
             angles, straight or curved lines) -> straightened word crops in reading order
          -> optional clean page (white background, matras aligned)
"""
from __future__ import annotations

from .layout import compose_page, layout, word_crops
from .orient import CLASSES, OrientationClassifier
from .page_words import detect_words


class PhonePagePipeline:
    def __init__(self, orient_weights=None, word_weights=None, imgsz: int = 1280, conf: float = 0.35,
                 orient_model=None, word_model=None, **detect_kw):
        self.orient = None
        if orient_weights is not None or orient_model is not None:
            self.orient = OrientationClassifier(orient_weights, model=orient_model)
        if word_model is None:
            from ultralytics import YOLO
            word_model = YOLO(word_weights)
        self.det, self.imgsz, self.conf, self.detect_kw = word_model, imgsz, conf, detect_kw

    def __call__(self, image, clean_page: bool = True):
        k, oc = 0, 1.0
        page = image
        if self.orient is not None:
            page, k, oc = self.orient.upright(image)
        boxes, info = detect_words(self.det, page, imgsz=self.imgsz, conf=self.conf, **self.detect_kw)
        lines = layout(boxes)
        crops = word_crops(page, boxes, lines)
        return {
            'orientation': CLASSES[k], 'orientation_conf': oc, 'page': page,
            'boxes': boxes, 'lines': lines, 'crops': crops, 'zoomed': info['zoomed'],
            'clean': compose_page(crops) if clean_page else None,
        }
