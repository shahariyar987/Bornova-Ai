"""Segmentation v2 page layout: line grouping, per-line/per-word angles, order, crops, clean page."""
import math

import numpy as np
import pytest

from bornova.preprocess import layout as LY
from bornova.preprocess.page_eval import pair_f1


def synth_page(rng, n_lines=9, base=None, dev=3.0, curve_p=0.4, spacing=110, tilt_boxes=False):
    """Word boxes of a page: one base slope, per-line deviation, some bowed lines.
    Returns boxes, gold line index, gold position in line, true angle per word."""
    base = rng.uniform(-8, 8) if base is None else base
    boxes, gl, gp, ang = [], [], [], []
    for li in range(n_lines):
        a = math.radians(base + rng.uniform(-dev, dev))
        k = rng.choice([-1, 1]) * rng.uniform(4e-5, 1.2e-4) if rng.random() < curve_p else 0.0
        x, p = 60 + rng.uniform(0, 40), 0
        while x < 1100:
            w, h = rng.uniform(60, 180), rng.uniform(38, 52)
            xc = x + w / 2
            yc = 100 + li * spacing + math.tan(a) * xc + k * (xc - 580) ** 2 + rng.normal(0, 3)
            if tilt_boxes:   # axis-aligned hull of a tilted word, as a detector returns it
                W = w * math.cos(a) + h * abs(math.sin(a)); H = w * abs(math.sin(a)) + h * math.cos(a)
            else:
                W, H = w, h
            boxes.append([xc - W / 2, yc - H / 2, xc + W / 2, yc + H / 2])
            gl.append(li); gp.append(p); p += 1
            ang.append(math.degrees(math.atan(math.tan(a) + 2 * k * (xc - 580))))
            x += w + rng.uniform(15, 45)
    return np.array(boxes), np.array(gl), np.array(gp), np.array(ang)


def shuffled(rng, B, gl, gp, ang):
    p = rng.permutation(len(B))
    return B[p], gl[p], gp[p], ang[p]


def test_mixed_skew_and_curved_lines():
    rng = np.random.default_rng(0)
    f1s, errs, ordered = [], [], 0
    for _ in range(60):
        B, gl, gp, ang = shuffled(rng, *synth_page(rng))
        L = LY.layout(B)
        f1s.append(pair_f1([o['idx'] for o in L], gl, gp)['F1'])
        firsts = [int(np.median(gl[o['idx']])) for o in L]
        ordered += firsts == sorted(firsts)
        errs += [abs(a - ang[k]) for o in L for k, a in zip(o['idx'], o['angles'])]
    assert np.mean(f1s) > 0.98
    assert ordered == 60
    assert np.mean(errs) < 1.2                       # straightening leaves < ~1 degree on average


@pytest.mark.parametrize('base', [5, 10, 12])
def test_skewed_page_grouping(base):
    rng = np.random.default_rng(1)
    f1s = []
    for _ in range(20):
        sign = 1 if rng.random() < 0.5 else -1
        B, gl, gp, _ = shuffled(rng, *synth_page(rng, n_lines=12, base=sign * base, dev=2, curve_p=0,
                                                  spacing=95, tilt_boxes=True))
        f1s.append(pair_f1(LY.group_lines(B), gl, gp)['F1'])
    assert np.mean(f1s) > 0.99


def test_skew_pass_helps_at_12_degrees():
    rng = np.random.default_rng(2)
    on, off = [], []
    for _ in range(20):
        B, gl, gp, _ = synth_page(rng, n_lines=12, base=12, dev=2, curve_p=0, spacing=95, tilt_boxes=True)
        on.append(pair_f1(LY.group_lines(B, skew_pass=True), gl, gp)['F1'])
        off.append(pair_f1(LY.group_lines(B, skew_pass=False), gl, gp)['F1'])
    assert np.mean(on) > np.mean(off)


def test_opposite_slopes_on_one_page():
    rng = np.random.default_rng(3)
    boxes, signs = [], []
    for li, deg in enumerate([4, -3, 0, 4]):
        x = 60.0
        while x < 1000:
            w, h = 120, 45
            yc = 120 + li * 220 + math.tan(math.radians(deg)) * (x + w / 2)
            boxes.append([x, yc - h / 2, x + w, yc + h / 2]); x += w + 30
        signs.append(deg)
    L = LY.layout(np.array(boxes))
    got = [float(np.median(o['angles'])) for o in L]
    assert len(L) == 4
    for g, d in zip(got, signs):
        assert abs(g - d) < 1.0


def test_curved_line_gets_varying_angles():
    xs = np.arange(60, 1100, 150.0)
    boxes = [[x, 300 + 2e-4 * (x + 50 - 580) ** 2 - 22, x + 100, 300 + 2e-4 * (x + 50 - 580) ** 2 + 22] for x in xs]
    o = LY.layout(np.array(boxes))[0]
    assert o['degree'] == 2
    assert o['angles'][0] < -5 and o['angles'][-1] > 5      # falls then rises: a bowl


def test_single_word_line_borrows_angle():
    boxes = [[60 + i * 150, 100 + i * 150 * math.tan(math.radians(5)), 180 + i * 150,
              145 + i * 150 * math.tan(math.radians(5))] for i in range(6)]
    boxes.append([300, 400, 420, 445])
    L = LY.layout(np.array(boxes))
    single = [o for o in L if len(o['idx']) == 1][0]
    assert abs(single['angles'][0] - 5) < 1


def test_empty_and_one_box():
    assert LY.layout(np.zeros((0, 4))) == []
    L = LY.layout([[10, 10, 50, 30]])
    assert L[0]['idx'] == [0] and L[0]['angles'] == [0.0]


def test_crops_and_clean_page():
    rng = np.random.default_rng(4)
    B, *_ = synth_page(rng, n_lines=5)
    page = np.full((1300, 1500, 3), 200, np.uint8)
    for b in B:
        page[int(b[1]) + 5:int(b[3]) - 5, int(b[0]) + 5:int(b[2]) - 5] = 30
    crops = LY.word_crops(page, B)
    assert len(crops) == len(B) and all(c['image'].size > 0 for c in crops)
    assert [c['line'] for c in crops] == sorted(c['line'] for c in crops)
    clean = LY.compose_page(crops)
    assert clean.ndim == 2 and clean.dtype == np.uint8 and clean.max() == 255


def test_straight_crop_levels_a_tilted_bar():
    import cv2
    page = np.full((400, 600, 3), 230, np.uint8)
    rect = ((300, 200), (300, 40), 10)                   # 10 degrees, clockwise in image
    cv2.fillPoly(page, [cv2.boxPoints(rect).astype(np.int32)], (20, 20, 20))
    pts = cv2.boxPoints(rect)
    box = [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]
    crop = LY.straight_crop(page, box, 10.0)
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    rows = np.where((g < 128).mean(1) > 0.5)[0]
    assert 30 <= len(rows) <= 50                         # the bar is level again (about 40 px tall)


def test_headline_row_finds_matra():
    g = np.full((60, 120), 255, np.uint8)
    g[12:15, 5:115] = 0                                   # matra
    g[15:50, 30:34] = 0; g[15:50, 80:84] = 0              # stems
    assert 12 <= LY.headline_row(g) <= 14


@pytest.mark.parametrize('mark', ['!', '?'])
def test_straight_crop_keeps_dot_and_descender_on_steep_words(mark):
    """rub_hr_5 ("কি অবস্থা?"): on a ~20 degree line the '?' after a word was cut off by the
    geometric crop size."""
    import cv2
    for deg in (5, 12, 20, 25):
        w = np.full((140, 520, 3), 235, np.uint8)
        cv2.putText(w, 'abcdefg', (10, 95), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.6, (40, 30, 30), 6)
        if mark == '!':
            cv2.line(w, (470, 30), (462, 90), (40, 30, 30), 7)
        else:                                                          # hook of '?'
            cv2.ellipse(w, (470, 45), (18, 18), 0, 180, 450, (40, 30, 30), 7)
            cv2.line(w, (470, 63), (466, 90), (40, 30, 30), 7)
        cv2.circle(w, (466 if mark == '?' else 458, 112), 7, (40, 30, 30), -1)   # the separate dot
        M = cv2.getRotationMatrix2D((260, 70), deg, 1)
        M[0, 2] += 190; M[1, 2] += 380
        page = cv2.warpAffine(w, M, (900, 900), borderValue=(235, 235, 235))
        g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) < 128
        ys, xs = np.where(g)
        crop = LY.straight_crop(page, [xs.min() - 2, ys.min() - 2, xs.max() + 2, ys.max() + 2], -deg)
        kept = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 128).sum() / g.sum()
        assert kept > 0.97, (mark, deg, kept)


def test_one_steep_line_does_not_tilt_the_rest():
    """rub_hr_5: 'ভালো আছে।' (straight) above 'কি অবস্থা? ?' (about 25 degrees, the only line
    with 3 boxes). The skew pass used to tilt the frame by that one line and split the straight one."""
    B = np.array([[452, 110, 550, 165], [553, 112, 663, 157], [608, 153, 632, 183],
                  [540, 155, 638, 210], [486, 186, 536, 237]], float)
    lines = [sorted(o['idx']) for o in LY.layout(B)]
    assert sorted(lines) == [[0, 1], [2, 3, 4]]
    assert LY.layout(B)[0]['idx'] == [0, 1]                       # reading order: top line first
