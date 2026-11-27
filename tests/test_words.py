import cv2
import numpy as np

from bornova.preprocess.robust import CONDITIONS, corrupt, deskew, rot, rot_boxes
from bornova.preprocess.segment import box_iou
from bornova.preprocess.words import (center_match, lift_boxes, pad_aspect, score, segment_words,
                                      word_errors)
from bornova.preprocess.yolo_words import crop_words, dedupe_words, segment_document, segment_page


def fake_line(n=3, H=100, wpx=90, gap=60, x0=30):
    """White line image with n 'words': a matra bar plus dense vertical strokes below it."""
    im = np.full((H, 2 * x0 + n * wpx + (n - 1) * gap, 3), 255, np.uint8)
    boxes = []
    for k in range(n):
        x = x0 + k * (wpx + gap)
        cv2.line(im, (x, 35), (x + wpx, 35), (0, 0, 0), 3)
        for sx in range(x + 4, x + wpx, 6):
            cv2.line(im, (sx, 35), (sx, 70), (0, 0, 0), 3)
        boxes.append((x, 35, x + wpx, 70))
    return im, boxes


def fake_page(angle=0.0):
    im = np.full((400, 600, 3), 255, np.uint8)
    for y in range(50, 360, 60):
        cv2.line(im, (50, y), (550, y), (0, 0, 0), 8)
    return rot(im, angle)[0] if angle else im


class FakeLines:
    def __init__(self, boxes): self.boxes = boxes
    def detect(self, page): return self.boxes


class FakeWords:
    def __init__(self, boxes): self.boxes = boxes
    def detect_batch(self, crops): return [list(self.boxes) for _ in crops]


def test_gap_baseline_finds_words():
    im, gold = fake_line()
    pred = segment_words(im)
    assert len(pred) == 3
    assert all(max(box_iou(p, g) for p in pred) > 0.7 for g in gold)


def test_pad_aspect_keeps_line_and_scale():
    im = np.zeros((10, 50, 3), np.uint8)
    out = pad_aspect(im, 18)
    assert out.shape == (10, 180, 3) and (out[:, :50] == im).all()
    wide = np.zeros((10, 500, 3), np.uint8)
    assert pad_aspect(wide, 18) is wide


def test_lift_boxes():
    assert lift_boxes([(1, 2, 3, 4)], (10, 20, 99, 99)) == [(11, 22, 13, 24)]


def test_score_and_center_match():
    g = [[(0, 0, 10, 10), (20, 0, 30, 10)]]
    assert score(g, g)["f1"] == 1.0
    assert center_match([(1, 1, 11, 11)], [(0, 0, 10, 10)]) == (1, 0, 0)


def test_word_errors_merge_and_split():
    e = word_errors([(0, 0, 30, 10)], [(0, 0, 10, 10), (20, 0, 30, 10)], small_w=2)
    assert e["merge"] == 1
    e = word_errors([(0, 0, 12, 10), (18, 0, 30, 10)], [(0, 0, 30, 10)], small_w=2)
    assert e["split"] == 1


def test_word_errors_miss_and_extra():
    e = word_errors([(100, 0, 120, 10)], [(0, 0, 10, 10)], small_w=2)
    assert e["miss"] == 1 and e["extra"] == 1


def test_segment_page_lifts_words_in_reading_order():
    page = np.full((200, 300, 3), 255, np.uint8)
    words = segment_page(page, FakeLines([(10, 10, 290, 60), (10, 110, 290, 160)]),
                         FakeWords([(5, 5, 50, 40), (100, 5, 150, 40)]))
    assert [(w["line_idx"], w["word_idx"]) for w in words] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert words[0]["box"] == (11, 11, 56, 46) and words[2]["box"] == (11, 111, 56, 146)


def test_dedupe_keeps_word_in_nearest_line():
    words = [{"line_idx": 0, "word_idx": 0, "box": (10, 40, 50, 60), "line_box": (0, 0, 100, 50)},
             {"line_idx": 1, "word_idx": 0, "box": (12, 42, 50, 60), "line_box": (0, 40, 100, 90)}]
    kept = dedupe_words(words)
    assert len(kept) == 1 and kept[0]["line_idx"] == 1


def test_crop_words():
    page = np.zeros((100, 100, 3), np.uint8)
    (c,) = crop_words(page, [{"box": (10, 10, 20, 30)}], pad=2)
    assert c.shape == (25, 15, 3)


def test_deskew_finds_angle_and_ignores_blank_page():
    assert abs(deskew(fake_page(6)) + 6) <= 1.0
    assert deskew(fake_page(0)) == 0.0
    assert deskew(np.full((300, 300, 3), 255, np.uint8)) == 0.0


def test_segment_document_straightens_only_when_needed():
    empty = FakeWords([])
    r = segment_document(fake_page(6), FakeLines([]), empty)
    assert abs(r["angle"] + 6) <= 1.0 and r["words"] == []
    r = segment_document(fake_page(0), FakeLines([]), empty)
    assert r["angle"] == 0.0


def test_rot_zero_keeps_boxes():
    im, gold = fake_line()
    out, M = rot(im, 0)
    assert out.shape == im.shape
    assert all(abs(a - b) <= 1 for g, h in zip(gold, rot_boxes(gold, M, im.shape[1], im.shape[0])) for a, b in zip(g, h))


def test_every_corruption_keeps_shape_and_box_count():
    im, gold = fake_line()
    for name in CONDITIONS:
        out, g = corrupt(name, im, gold, np.random.default_rng(0))
        assert len(g) == len(gold)
        if not name.startswith("rot"):
            assert out.shape == im.shape
