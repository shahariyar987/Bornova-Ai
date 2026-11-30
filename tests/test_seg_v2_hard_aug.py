"""Segmentation v2, detector round 2: hard training examples (struck words, margins, zoom crops)."""
import numpy as np
import cv2

from bornova.preprocess import hard_aug as HA


def _page(seed=0):
    rng = np.random.RandomState(seed)
    p = np.full((1200, 900, 3), (232, 236, 238), np.uint8)
    boxes = []
    for li in range(9):
        x = 120
        while x < 760:
            t = 'abcdefgh'[:rng.randint(3, 8)]
            y = 140 + li * 110
            cv2.putText(p, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (120, 40, 20), 3)
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
            boxes.append([x - 3, y - th - 6, x + tw + 3, y + 10]); x += tw + 40
    return p, boxes


def _ink_inside(img, b):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    return (g[max(y1, 0):y2, max(x1, 0):x2] < 128).mean()


def test_ink_colour_is_the_pen():
    p, b = _page()
    col = HA.ink_colour(p, b)
    assert abs(col[0] - 120) < 40 and col[2] < 80


def test_struck_words_get_class_1_and_extra_ink():
    p, b = _page()
    img, b2, c2 = HA.add_hard(p, b, [0] * len(b), np.random.RandomState(1), p_strike=1, p_ruled=0, p_margin=0, p_under=0)
    s = [i for i, c in enumerate(c2) if c == HA.STRUCK]
    assert 1 <= len(s) <= max(2, int(0.1 * len(b)))
    for i in s:
        assert _ink_inside(img, b2[i]) > _ink_inside(p, b[i])
    assert b2 == [list(map(float, x)) for x in b]                # drawing never moves boxes


def test_margin_and_ruled_lines_stay_outside_labels():
    p, b = _page()
    img, b2, c2 = HA.add_hard(p, b, [0] * len(b), np.random.RandomState(2), p_strike=0, p_ruled=1, p_margin=1, p_under=0)
    assert set(c2) == {0} and len(b2) == len(b)
    assert (img.astype(int) - p).any()                           # something was drawn
    left = int(min(x[0] for x in b))
    assert (np.abs(img[:, :left].astype(int) - p[:, :left]).sum(2) > 30).any()   # margin left of the text


def test_classes_stay_aligned_through_phone_aug():
    p, b = _page()
    cls = [i % 2 for i in range(len(b))]
    for s in range(10):
        img, bx, c = HA.phone_like_cls(p, b, cls, p, np.random.RandomState(s), **HA.PA.WORDS)
        assert len(bx) == len(c) and len(bx) >= len(b) - 2
        assert abs(sum(c) - sum(cls)) <= 2


def test_zoom_crop_enlarges_and_leaves_no_half_words():
    p, b = _page()
    for s in range(10):
        img, bx, c = HA.zoom_crop(p, b, [0] * len(b), np.random.RandomState(s))
        assert 1598 <= max(img.shape[:2]) <= 1600 and bx
        h_before = np.median([x[3] - x[1] for x in b])
        assert np.median([x[3] - x[1] for x in bx]) > 1.5 * h_before
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128
        m = np.zeros_like(g)
        for x1, y1, x2, y2 in bx:
            m[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = True
        assert g[~m].mean() < 0.002                              # no ink outside the kept boxes


def test_four_versions_and_blank_page():
    p, b = _page()
    v = HA.train_versions(p, b, [0] * len(b), p, np.random.RandomState(3))
    assert len(v) == 4 and all(len(x[1]) == len(x[2]) for x in v)
    bp = HA.blank_page(np.random.RandomState(0))
    assert bp.shape == (1600, 1200, 3)
    assert HA.yolo_lines_cls([[0, 0, 50, 20]], [1], 100, 40) == ['1 0.250000 0.250000 0.500000 0.500000']
