"""Tests for tilted word boxes (oriented.py), steep-word recovery (steep.py) and
direction-aware line finding (lines_dir.py). Synthetic pages only: no data, no weights."""
import cv2
import numpy as np

from bornova.preprocess.lines_dir import direction_lines
from bornova.preprocess.oriented import ink_direction, oriented_words, word_ink_points
from bornova.preprocess.steep import arrange_lines, merge_steep, rotate_bound


def _word(page, centre, length, angle_deg, thick=30):
    """Draw a word-like stroke; image coordinates, rising = negative angle. Returns its axis box."""
    a = np.deg2rad(angle_deg)
    d = np.array([np.cos(a), np.sin(a)]) * length / 2
    c = np.array(centre, float)
    p0, p1 = (c - d).astype(int), (c + d).astype(int)
    cv2.line(page, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (0, 0, 0), thick)
    x0, y0 = np.minimum(p0, p1) - thick
    x1, y1 = np.maximum(p0, p1) + thick
    return [int(x0), int(y0), int(x1), int(y1)]


def _blank(h=600, w=900):
    return np.full((h, w, 3), 255, np.uint8)


def test_ink_direction_finds_tilt():
    page = _blank()
    box = _word(page, (400, 300), 160, -25)
    ang, elong = ink_direction(word_ink_points(page, box))
    assert abs(ang - (-25)) < 4 and elong > 3


def test_oriented_words_straightens_level_and_tilted():
    page = _blank()
    boxes = [_word(page, (200, 150), 120, 0), _word(page, (500, 350), 140, 30)]
    words = oriented_words(page, boxes)
    angles = sorted(round(w["angle"]) for w in words)
    assert abs(angles[0]) <= 3 and abs(angles[1] - 30) <= 4
    for w in words:                                   # crops come out wider than tall
        h, wd = w["image"].shape[:2]
        assert wd > h


def test_rotate_bound_keeps_whole_page():
    page = _blank(400, 600)
    rot, M = rotate_bound(page, 90)
    assert rot.shape[:2] == (600, 400) and M.shape == (2, 3)


def test_merge_steep_drops_fragment_inside_level_word():
    page = _blank()
    box = _word(page, (400, 300), 200, 0)
    x0, y0, x1, y1 = box
    frag = np.array([[x1 - 30, y0], [x1, y0], [x1, y1], [x1 - 30, y1]], float)   # piece of the level word
    B, Q = merge_steep(page, [box], [frag])
    assert len(B) == 1 and Q[0] is None


def test_arrange_lines_puts_steep_word_on_its_own_line():
    page = _blank()
    boxes = [_word(page, (150 + 150 * i, 100), 110, 0) for i in range(3)]
    sb = _word(page, (700, 400), 180, 60)
    q = cv2.boxPoints(((700, 400), (215, 40), 60)).astype(float)
    B, Q = merge_steep(page, boxes + [sb], [q])       # page boxes + quads found on rotated passes
    lines = arrange_lines(B, Q)
    assert len(lines) == 2


def test_direction_lines_straight_page_order():
    page = _blank()
    boxes = []
    for r in range(3):
        for c in range(4):
            boxes.append(_word(page, (120 + 170 * c, 100 + 130 * r), 100, 0))
    lines = direction_lines(page, boxes)
    assert len(lines) == 3
    for r, ln in enumerate(lines):
        assert sorted(ln["idx"]) == list(range(4 * r, 4 * r + 4))
        xs = [boxes[i][0] for i in ln["idx"]]
        assert xs == sorted(xs)                       # left to right


def test_direction_lines_follows_a_descending_line():
    page = _blank(800, 900)
    level = [_word(page, (120 + 170 * c, 100), 100, 0) for c in range(4)]
    centres = [(250 + 105 * k, 300 + 105 * k) for k in range(3)]
    slope = [_word(page, c, 100, 45) for c in centres]
    quads = [None] * 4 + [cv2.boxPoints((c, (135, 36), 45)).astype(float) for c in centres]
    lines = direction_lines(page, level + slope, quads)
    groups = sorted(sorted(ln["idx"]) for ln in lines)
    assert groups == [[0, 1, 2, 3], [4, 5, 6]]
