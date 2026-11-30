"""Segmentation v2 page-level word detection helpers, with a fake detector (no ultralytics)."""
import numpy as np

from bornova.preprocess.page_eval import centre_counts, drop_struck, iou_counts, match_pairs, pair_f1, prf_counts
from bornova.preprocess.page_words import clean_boxes, detect_words


class _T:
    def __init__(self, a): self.a = np.asarray(a, float)
    def cpu(self): return self
    def numpy(self): return self.a


class _Boxes:
    def __init__(self, xyxy, conf, cls=None):
        self.xyxy, self.conf = _T(xyxy), _T(conf)
        self.cls = _T(np.zeros(len(conf)) if cls is None else cls)


class _Res:
    def __init__(self, xyxy, conf, cls=None): self.boxes = _Boxes(xyxy, conf, cls)


class FakeDet:
    """Returns fixed boxes for the original page and other boxes for a zoomed canvas."""
    def __init__(self, page_shape, normal, zoomed=None):
        self.shape, self.normal, self.zoomed, self.calls = page_shape[:2], normal, zoomed, 0

    def predict(self, img, **kw):
        self.calls += 1
        out = self.normal if img.shape[:2] == self.shape else self.zoomed
        out = np.zeros((0, 4)) if out is None else np.asarray(out, float)
        return [_Res(out, np.full(len(out), 0.9))]


def _page():
    import cv2
    p = np.full((800, 1000, 3), 210, np.uint8)
    cv2.rectangle(p, (100, 100), (300, 160), (20, 20, 20), -1)    # a word
    cv2.rectangle(p, (305, 120), (312, 160), (20, 20, 20), -1)    # a dari next to it
    return p


def test_clean_drops_fragment_keeps_punctuation():
    B = [[95, 95, 320, 165], [100, 100, 190, 160], [303, 118, 314, 162]]
    assert clean_boxes(_page(), B) == [0, 2]


def test_optional_rules_are_off_by_default():
    B = [[95, 95, 320, 165], [400, 400, 500, 460], [0, 0, 20, 10]]   # empty box, tiny border box
    assert clean_boxes(_page(), B) == [0, 1, 2]
    assert clean_boxes(_page(), B, min_ink=0.03, edge=0.01) == [0]


def test_detect_words_normal_page_single_pass():
    page = _page()
    det = FakeDet(page.shape, [[95, 95, 320, 165], [303, 118, 314, 162]])
    P, info = detect_words(det, page)
    assert det.calls == 1 and not info['zoomed'] and len(P) == 2


def test_detect_words_large_text_unites_two_scales():
    page = _page()
    H, W = page.shape[:2]
    big = [[100, 100, 220, 260], [230, 100, 330, 260], [400, 300, 600, 460]]   # two fragments + a word, tall
    zoom_canvas = [[W / 2 + 100, H / 2 + 100, W / 2 + 330, H / 2 + 260]]       # whole first word, zoomed frame
    det = FakeDet(page.shape, big, zoom_canvas)
    P, info = detect_words(det, page)
    assert info['zoomed'] and det.calls == 2
    assert len(P) == 2                                        # fragments replaced by the whole word
    assert any(abs(p[0] - 100) < 1 and abs(p[2] - 330) < 1 for p in P)


def test_counts_and_order_metrics():
    G = [[0, 0, 10, 10], [20, 0, 30, 10]]
    P = [[0, 0, 10, 10], [50, 50, 60, 60]]
    assert iou_counts(P, G).tolist() == [1, 1, 1]
    assert centre_counts(P, G).tolist() == [1, 1, 1]
    assert match_pairs(P, G) == {0: 0}
    assert np.allclose(prf_counts([1, 1, 1]), (0.5, 0.5, 0.5))
    assert drop_struck(P, [[45, 45, 70, 70]]) == [P[0]]
    s = pair_f1([[0, 1, 2], [3, 4]], [0, 0, 0, 1, 1], [0, 1, 2, 0, 1])
    assert s['F1'] == 1.0
    s = pair_f1([[0, 2, 1]], [0, 0, 0], [0, 1, 2])
    assert s['tp'] == 0


class FakeDet2:
    """Two-class detector: returns word (0) and struck (1) boxes; records the NMS mode asked for."""
    def __init__(self, boxes, cls):
        self.boxes, self.cls, self.kw = boxes, cls, None

    def predict(self, img, **kw):
        self.kw = kw
        return [_Res(self.boxes, np.full(len(self.boxes), 0.9), self.cls)]


def test_two_class_detector_returns_words_only():
    page = _page()
    det = FakeDet2([[95, 95, 320, 165], [400, 400, 520, 460], [303, 118, 314, 162]], [0, 1, 0])
    P, _ = detect_words(det, page, word_class=0)
    assert det.kw.get('agnostic_nms') is True
    assert len(P) == 2 and not any(abs(p[0] - 400) < 1 for p in P)
    det1 = FakeDet2([[95, 95, 320, 165], [400, 400, 520, 460]], [0, 1])
    P1, _ = detect_words(det1, page)                     # round-1 behaviour unchanged: every box
    assert len(P1) == 2 and 'agnostic_nms' not in det1.kw
