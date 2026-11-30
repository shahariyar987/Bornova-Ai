"""Hard examples for the page-level word detector (segmentation v2, detector round 2).

Three failure modes seen on phone photos, and what this module adds to training data:

* struck-out words detected as words  -> class 1 'struck' (real BanglaWriting '*' boxes plus
  synthetic strike-throughs drawn over real words in the page's own ink colour). At inference
  only class 0 is kept, so the model learns the difference instead of ignoring it.
* margins, ruled lines, underlines detected as words -> drawn on the page as unlabeled ink
  (background), plus empty pages with only these marks (negatives).
* large handwriting split into pieces -> zoom-in crops: a window of the page enlarged so words
  look 2-3x bigger; words cut by the window border are painted out.

All functions take and return BGR uint8 images and lists of [x1, y1, x2, y2] boxes with a
parallel list of class ids. A RandomState is passed in, so a given seed gives the same output.
"""
from __future__ import annotations

from contextlib import contextmanager

import cv2
import numpy as np

from . import phone_aug as PA

WORD, STRUCK = 0, 1


def ink_colour(img, boxes):
    """Median colour of the darkest pixels inside the word boxes (the pen)."""
    px = []
    for x1, y1, x2, y2 in boxes[:40]:
        c = img[int(y1):int(y2), int(x1):int(x2)].reshape(-1, 3)
        if len(c):
            g = c.mean(1)
            px.append(c[g <= np.percentile(g, 8)])
    if not px:
        return np.array([30.0, 30.0, 30.0])
    return np.median(np.concatenate(px), 0).astype(float)


def _poly(img, pts, col, t):
    cv2.polylines(img, [np.round(pts).astype(np.int32)], False, tuple(float(v) for v in col), int(t), cv2.LINE_AA)


def strike(img, box, col, rng):
    """Cross out one word: a line through the middle, a double line, a zigzag scribble or an X."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    t = max(2, int(h * rng.uniform(0.06, 0.14)))
    kind = rng.randint(4)
    if kind == 0:
        y = y1 + h * rng.uniform(0.35, 0.65)
        _poly(img, np.array([[x1 - 0.05 * w, y + rng.uniform(-.1, .1) * h], [x2 + 0.05 * w, y + rng.uniform(-.1, .1) * h]]), col, t)
    elif kind == 1:
        for f in (0.38, 0.62):
            y = y1 + h * (f + rng.uniform(-.05, .05))
            _poly(img, np.array([[x1, y], [x2, y + rng.uniform(-.08, .08) * h]]), col, t)
    elif kind == 2:
        n = max(3, int(w / (h * rng.uniform(0.25, 0.45))))
        xs = np.linspace(x1, x2, n)
        ys = np.where(np.arange(n) % 2 == 0, y1 + 0.2 * h, y2 - 0.2 * h) + rng.uniform(-.08, .08, n) * h
        _poly(img, np.stack([xs, ys], 1), col, t)
    else:
        _poly(img, np.array([[x1, y1 + .1 * h], [x2, y2 - .1 * h]]), col, t)
        _poly(img, np.array([[x1, y2 - .1 * h], [x2, y1 + .1 * h]]), col, t)
    return img


def ruled_lines(img, rng, spacing=None):
    """Light blue or grey printed lines behind the writing (the ink stays on top)."""
    H, W = img.shape[:2]
    sp = spacing or rng.uniform(0.025, 0.045) * H
    col = np.array([[205, 170, 120], [180, 180, 180], [210, 190, 160]][rng.randint(3)], float)
    a = rng.uniform(0.35, 0.8)
    paper = np.full_like(img, 255)
    for y in np.arange(rng.uniform(0.05, 0.12) * H, H, sp):
        cv2.line(paper, (0, int(y)), (W, int(y)), tuple(float(v) for v in col), max(1, int(H / 900)), cv2.LINE_AA)
    mix = (255 - a * (255 - paper.astype(float)))
    return np.minimum(img.astype(float), mix).astype(np.uint8)


def margin_lines(img, boxes, rng):
    """Red (sometimes double) vertical margin left of the text, sometimes a header line too."""
    H, W = img.shape[:2]
    left = min([b[0] for b in boxes], default=0.1 * W)
    x = left - rng.uniform(0.01, 0.04) * W
    if x < 4:
        return img
    col = (rng.uniform(40, 90), rng.uniform(40, 90), rng.uniform(170, 230))
    t = max(1, int(W / rng.uniform(500, 900)))
    out = img.copy()
    cv2.line(out, (int(x), 0), (int(x), H), col, t, cv2.LINE_AA)
    if rng.rand() < 0.4:
        cv2.line(out, (int(x - 6 * t), 0), (int(x - 6 * t), H), col, t, cv2.LINE_AA)
    if rng.rand() < 0.3:
        top = min([b[1] for b in boxes], default=0.1 * H)
        y = top - rng.uniform(0.01, 0.03) * H
        if y > 4:
            cv2.line(out, (0, int(y)), (W, int(y)), col, t, cv2.LINE_AA)
    return np.minimum(img, out)


def underlines(img, boxes, col, rng, p=0.08):
    """Pen underlines below a few words or short runs of words (not part of any box)."""
    out = img
    for x1, y1, x2, y2 in boxes:
        if rng.rand() < p:
            h = y2 - y1
            y = y2 + h * rng.uniform(0.05, 0.25)
            ext = (x2 - x1) * rng.uniform(1.0, 2.5)
            t = max(2, int(h * rng.uniform(0.05, 0.1)))
            _poly(out, np.array([[x1, y], [x1 + ext, y + rng.uniform(-.15, .15) * h]]), col, t)
    return out


def add_hard(img, boxes, cls, rng, p_strike=0.5, p_ruled=0.35, p_margin=0.4, p_under=0.3, strike_frac=0.06):
    """Draw the hard cases on an upright page. Returns (img, boxes, cls)."""
    img, boxes, cls = img.copy(), [list(map(float, b)) for b in boxes], list(cls)
    col = ink_colour(img, [b for b, c in zip(boxes, cls) if c == WORD])
    if rng.rand() < p_ruled:
        img = ruled_lines(img, rng)
    if rng.rand() < p_margin:
        img = margin_lines(img, boxes, rng)
    if rng.rand() < p_strike:
        cand = [i for i, (b, c) in enumerate(zip(boxes, cls)) if c == WORD and (b[2] - b[0]) > 1.2 * (b[3] - b[1])]
        k = min(len(cand), max(1, int(round(strike_frac * len(cand)))))
        for i in rng.choice(cand, k, replace=False) if cand else []:
            strike(img, boxes[i], col, rng)
            cls[i] = STRUCK
    if rng.rand() < p_under:
        img = underlines(img, [b for b, c in zip(boxes, cls) if c == WORD], col, rng)
    return img, boxes, cls


@contextmanager
def _keep_all_boxes():
    """phone_aug drops boxes that become tiny after clipping; keep their slots so classes stay aligned."""
    orig = PA.move_boxes

    def move(boxes, M, W, H):
        out = []
        for x1, y1, x2, y2 in boxes:
            pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
            q = cv2.perspectiveTransform(pts, np.asarray(M, np.float64)).reshape(-1, 2)
            a, b = np.clip(q.min(0), 0, [W, H])
            c, d = np.clip(q.max(0), 0, [W, H])
            out.append([float(a), float(b), float(c), float(d)])
        return out

    PA.move_boxes = move
    try:
        yield
    finally:
        PA.move_boxes = orig


def phone_like_cls(img, boxes, cls, other, rng, **kw):
    """phone_aug.phone_like that keeps the class of each box; tiny boxes are dropped afterwards."""
    with _keep_all_boxes():
        img, bx = PA.phone_like(img, boxes, other, rng, **kw)
    keep = [i for i, (x1, y1, x2, y2) in enumerate(bx) if x2 - x1 > 2 and y2 - y1 > 2]
    return img, [bx[i] for i in keep], [cls[i] for i in keep]


def zoom_crop(img, boxes, cls, rng, frac=(0.3, 0.55), max_side=1600):
    """Enlarge a window of the page so words look 2-3x bigger. Words cut by the window border
    are painted over with the paper colour, so no unlabeled half-word is left in the crop."""
    H, W = img.shape[:2]
    B = np.asarray(boxes, float).reshape(-1, 4)
    if not len(B):
        return None
    f = rng.uniform(*frac)
    w, h = f * W, min(f * W * rng.uniform(0.8, 1.4), H)
    c = B[rng.randint(len(B))]
    X1 = int(np.clip((c[0] + c[2]) / 2 - w * rng.uniform(0.2, 0.8), 0, max(W - w, 0)))
    Y1 = int(np.clip((c[1] + c[3]) / 2 - h * rng.uniform(0.2, 0.8), 0, max(H - h, 0)))
    X2, Y2 = int(min(X1 + w, W)), int(min(Y1 + h, H))
    crop = img[Y1:Y2, X1:X2].copy()
    paper = np.median(crop.reshape(-1, 3), 0)
    keep = []
    for i, b in enumerate(B):
        ix = min(b[2], X2) - max(b[0], X1)
        iy = min(b[3], Y2) - max(b[1], Y1)
        if ix <= 0 or iy <= 0:
            continue
        if b[0] >= X1 and b[1] >= Y1 and b[2] <= X2 and b[3] <= Y2:
            keep.append(i)
        else:                                             # cut word: paint its visible part away
            a0, b0 = int(max(b[0], X1)) - X1, int(max(b[1], Y1)) - Y1
            a1, b1 = int(min(b[2], X2)) - X1, int(min(b[3], Y2)) - Y1
            crop[b0:b1, a0:a1] = paper
    if not keep:
        return None
    s = max_side / max(crop.shape[:2])
    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)),
                      interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    nb = [[(B[i, 0] - X1) * s, (B[i, 1] - Y1) * s, (B[i, 2] - X1) * s, (B[i, 3] - Y1) * s] for i in keep]
    return crop, nb, [cls[i] for i in keep]


def blank_page(rng, size=(1600, 1200), other=None):
    """A page with no words: paper, ruled lines, margin, sometimes faint show-through. Label: empty."""
    H, W = size
    paper = np.clip(np.full((H, W, 3), rng.uniform(215, 250, 3)) + rng.normal(0, 3, (H, W, 3)), 0, 255).astype(np.uint8)
    img = ruled_lines(paper, rng) if rng.rand() < 0.8 else paper
    if rng.rand() < 0.7:
        img = margin_lines(img, [[rng.uniform(0.08, 0.2) * W, rng.uniform(0.08, 0.15) * H, W, H]], rng)
    if other is not None and rng.rand() < 0.5:
        img = PA.show_through(img, other, rng)
    return img


def yolo_lines_cls(boxes, cls, W, H):
    return [f'{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}'
            for (x1, y1, x2, y2), c in zip(boxes, cls)]


def train_versions(page, boxes, cls, other, rng):
    """The four training images made from one upright page (round 2 of the page detector):
    near-clean (+-2 deg, real labels only), two phone-like versions with hard cases drawn in,
    and one zoom-in crop with hard cases. Returns a list of (img, boxes, cls)."""
    out = [phone_like_cls(page, boxes, cls, other, rng, clean=True, **PA.WORDS)]
    for _ in range(2):
        im, b, c = add_hard(page, boxes, cls, rng)
        out.append(phone_like_cls(im, b, c, other, rng, **PA.WORDS))
    im, b, c = add_hard(page, boxes, cls, rng)
    z = zoom_crop(im, b, c, rng)
    if z is not None:
        out.append(phone_like_cls(*z, other, rng, **dict(PA.WORDS, max_skew=4.0)))
    return out
