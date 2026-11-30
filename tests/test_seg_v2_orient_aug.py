"""Segmentation v2 orientation helpers and phone-like augmentation."""
import numpy as np
import pytest

from bornova.preprocess import orient, phone_aug


def test_rotate_undo_roundtrip():
    img = np.arange(6 * 4 * 3, dtype=np.uint8).reshape(6, 4, 3)
    for k in range(4):
        assert np.array_equal(orient.undo(orient.rotate(img, k), k), img)


def test_to_square_keeps_everything():
    img = np.full((300, 100, 3), 255, np.uint8)
    img[:, :15] = 0; img[:, -15:] = 0                     # dark left/right bands must survive
    sq = orient.to_square(img, 120)
    assert sq.shape == (120, 120, 3)
    dark = np.where((sq[:, :, 0] < 128).all(0))[0]        # columns dark from top to bottom
    assert dark.min() < 60 < dark.max() and dark.max() - dark.min() >= 30   # both bands, 40 px apart


class _Probs:
    def __init__(self, k): self.top1, self.top1conf = k, 0.99


class _Res:
    def __init__(self, k): self.probs = _Probs(k)


class FakeCls:
    """Predicts orientation from a marker: the dark corner tells how the page was turned."""
    names = {0: 'r000', 1: 'r090', 2: 'r180', 3: 'r270'}

    def predict(self, img, **kw):
        h, w = img.shape[:2]
        q = [img[:h // 2, :w // 2], img[:h // 2, w // 2:], img[h // 2:, w // 2:], img[h // 2:, :w // 2]]
        return [_Res(int(np.argmin([x.mean() for x in q])))]   # top-left, top-right, bottom-right, bottom-left


def test_classifier_wrapper_upright_and_consistency():
    page = np.full((200, 200, 3), 255, np.uint8); page[:40, :40] = 0      # marker top-left = upright
    clf = orient.OrientationClassifier(model=FakeCls())
    for k in range(4):
        up, kk, _ = clf.upright(orient.rotate(page, k))
        assert kk == k and np.array_equal(up, page)
    assert clf.consistency(page) == 4


def _text_page():
    import cv2
    p = np.full((1100, 800, 3), 235, np.uint8)
    boxes = [[100, 100, 400, 200], [450, 600, 700, 680]]
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(p, (x1, y1), (x2, y2), (0, 0, 0), -1)
    return p, boxes


@pytest.mark.parametrize('preset', [phone_aug.WORDS, phone_aug.ORIENT])
def test_boxes_follow_the_text(preset):
    import cv2
    page, boxes = _text_page()
    for seed in range(25):
        rng = np.random.RandomState(seed)
        img, bx = phone_aug.phone_like(page, boxes, page, rng, clean=(seed % 3 == 0), **preset)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
        assert len(bx) == 2
        for x1, y1, x2, y2 in bx:
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            inside = g[cy - 3:cy + 4, cx - 3:cx + 4].mean()
            above = g[max(0, int(y1) - 10):max(1, int(y1) - 3), cx - 3:cx + 4]
            if above.size:
                assert inside <= above.mean()


def test_same_seed_same_image():
    page, boxes = _text_page()
    a = phone_aug.phone_like(page, boxes, page, np.random.RandomState(7), **phone_aug.WORDS)
    b = phone_aug.phone_like(page, boxes, page, np.random.RandomState(7), **phone_aug.WORDS)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_yolo_lines_and_shrink():
    img, b = phone_aug.shrink(np.zeros((3200, 1600, 3), np.uint8), [[0, 0, 3200, 1600]], 1600)
    assert img.shape[:2] == (1600, 800) and b == [[0.0, 0.0, 1600.0, 800.0]]
    assert phone_aug.yolo_lines([[0, 0, 50, 20]], 100, 40) == ['0 0.250000 0.250000 0.500000 0.500000']


# ---- the module must reproduce the 29 Nov dataset scripts pixel for pixel ----
import ast
import os

_LEG = os.path.join(os.path.dirname(__file__), 'legacy')


def _legacy(name, extra=None):
    import cv2
    src = open(os.path.join(_LEG, name), encoding='utf-8').read()
    ns = dict(np=np, cv2=cv2, **(extra or {}))
    for node in ast.parse(src).body:          # only the function definitions, nothing that runs
        if isinstance(node, ast.FunctionDef):
            exec(ast.get_source_segment(src, node), ns)
    return ns


def _demo_page():
    import cv2
    p = np.full((900, 700, 3), 230, np.uint8)
    for i in range(12):
        cv2.putText(p, 'abcabc', (40, 60 + i * 70), 0, 1.5, (0, 0, 0), 3)
    return p, [[40, 30 + i * 70, 300, 70 + i * 70] for i in range(12)]


def test_reproduces_orient_ds_v1():
    o = _legacy('or2_aug.py', {'SIZE': 512})
    page, _ = _demo_page()
    other = 255 - page[::-1]
    for s in range(30):
        a = o['phone_like'](page, other, np.random.RandomState(s))
        b, _ = phone_aug.phone_like(page, None, other, np.random.RandomState(s), **phone_aug.ORIENT)
        assert np.array_equal(a, b), s
        assert np.array_equal(o['to_square'](a), orient.to_square(a))


def test_reproduces_page_words_v1():
    w = _legacy('pw2_aug.py')
    page, boxes = _demo_page()
    other = 255 - page[::-1]
    for s in range(30):
        for clean in (False, True):
            a, ab = w['phone_like'](page, boxes, other, np.random.RandomState(s), clean=clean)
            b, bb = phone_aug.phone_like(page, boxes, other, np.random.RandomState(s), clean=clean, **phone_aug.WORDS)
            assert np.array_equal(a, b) and np.allclose(np.array(ab), np.array(bb)), (s, clean)
