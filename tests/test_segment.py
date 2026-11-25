import numpy as np
import cv2

from bornova.preprocess.page import binarize, estimate_skew, rotate
from bornova.preprocess.segment import box_iou, match_lines, prf, read_yolo, segment_lines


def fake_page(n_lines=6, H=1200, W=900, seed=0):
    """White page with n_lines rows of black 'words' (filled ellipses)."""
    rng = np.random.default_rng(seed)
    page = np.full((H, W, 3), 255, np.uint8)
    gold, y = [], 80
    for _ in range(n_lines):
        x = 60
        top, bottom = y, y + 50
        while x < W - 150:
            w = int(rng.integers(40, 110))
            cv2.ellipse(page, (x + w // 2, y + 25), (w // 2, 20), 0, 0, 360, (0, 0, 0), -1)
            x += w + int(rng.integers(15, 35))
        gold.append((60, top, x, bottom))
        y += 150
    return page, gold


def test_finds_every_line():
    page, gold = fake_page()
    pred = segment_lines(page)
    tp, fp, fn = match_lines(pred, gold, thr=0.5)
    assert (tp, fp, fn) == (6, 0, 0)


def test_blank_page_gives_no_lines():
    assert segment_lines(np.full((500, 400), 255, np.uint8)) == []


def test_binarize_marks_ink():
    page, _ = fake_page(1)
    ink = binarize(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY))
    assert ink.max() == 255 and (ink > 0).mean() < 0.2


def test_skew_is_recovered():
    page, _ = fake_page()
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    tilted = rotate(gray, 3.0, border=255)
    angle = estimate_skew(binarize(tilted))
    assert abs(angle + 3.0) <= 0.5   # undoing a +3 degree tilt needs about -3


def test_iou_and_matching():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    tp, fp, fn = match_lines([(0, 0, 10, 10), (50, 50, 60, 60)], [(0, 0, 10, 10)])
    assert (tp, fp, fn) == (1, 1, 0)
    assert prf(1, 1, 0)["precision"] == 0.5


def test_read_yolo(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("0 0.5 0.25 1.0 0.1\n0 0.5 0.75 1.0 0.1\n", encoding="utf-8")
    assert read_yolo(str(p), 200, 100) == [(0, 20, 200, 30), (0, 70, 200, 80)]
