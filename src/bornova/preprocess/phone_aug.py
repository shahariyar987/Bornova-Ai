"""Phone-photo augmentation for training data (Stage 1 segmentation v2).

Applied to an upright page (and optionally its word boxes): coloured ink, show-through
from the back side, skew, placement on a table background seen at an angle, uneven light
and shadow, blur and JPEG. Boxes are moved with the same geometric transforms (corners
are transformed and the axis-aligned hull is kept).

The random draws happen in a fixed order, so a given RandomState seed always produces
the same image. Two presets reproduce the datasets built on 2026-11-29:
ORIENT (orient_ds_v1.zip) and WORDS (page_words_v1.zip).
"""
from __future__ import annotations

import cv2
import numpy as np

ORIENT = dict(max_skew=15.0, bg_scale=(0.65, 0.92), jitter=0.06, blur_max=1.5, jpeg_min=30, clean_p=0.25,
              bg_f32=True)
WORDS = dict(max_skew=8.0, bg_scale=(0.70, 0.92), jitter=0.05, blur_max=1.3, jpeg_min=35, clean_p=0.0)


def shrink(img, boxes, max_side: int = 1600):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img, [list(map(float, b)) for b in boxes]
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img, [[v * s for v in b] for b in boxes]


def move_boxes(boxes, M, W, H):
    """Transform boxes by a 3x3 matrix; keep the clipped axis-aligned hull."""
    out = []
    for x1, y1, x2, y2 in boxes:
        pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(pts, np.asarray(M, np.float64)).reshape(-1, 2)
        a, b = np.clip(q.min(0), 0, [W, H])
        c, d = np.clip(q.max(0), 0, [W, H])
        if c - a > 2 and d - b > 2:
            out.append([float(a), float(b), float(c), float(d)])
    return out


def paper(img):
    return np.median(img.reshape(-1, 3), axis=0)


def ink_tint(img, rng):
    col = [(170, 60, 20), (40, 40, 180), (90, 40, 30)][rng.randint(3)]   # BGR: blue, red, dark blue
    d = np.clip((1 - cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., None] / 255.0 - 0.15) / 0.85, 0, 1)
    return (img * (1 - d) + np.array(col) * d).astype(np.uint8)


def show_through(img, other, rng):
    o = cv2.GaussianBlur(cv2.flip(cv2.resize(other, (img.shape[1], img.shape[0])), 1), (0, 0), 2.0)
    a = rng.uniform(0.06, 0.2)
    return np.minimum(img.astype(np.float32), 255 - a * (255 - o.astype(np.float32))).astype(np.uint8)


def skew(img, boxes, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    out = cv2.warpAffine(img, M, (W, H), borderValue=tuple(map(float, paper(img))))
    return out, move_boxes(boxes, np.vstack([M, [0, 0, 1]]), W, H)


def on_background(img, boxes, rng, bg_scale=(0.70, 0.92), jitter=0.05, bg_f32=False):
    h, w = img.shape[:2]
    sc = rng.uniform(*bg_scale)
    W, H = int(w / sc), int(h / sc)
    bg = np.full((H, W, 3), rng.randint(20, 170, 3), np.float32)
    if bg_f32:                      # orient_ds_v1 added the noise in float32 (in place)
        bg += rng.normal(0, 8, bg.shape)
        bg = np.clip(bg, 0, 255).astype(np.uint8)
    else:                           # page_words_v1 added it in float64
        bg = np.clip(bg + rng.normal(0, 8, bg.shape), 0, 255).astype(np.uint8)
    x0, y0 = rng.randint(0, W - w + 1), rng.randint(0, H - h + 1)
    j = lambda: rng.uniform(-jitter, jitter)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[x0 + j() * w, y0 + j() * h], [x0 + w + j() * w, y0 + j() * h],
                      [x0 + w + j() * w, y0 + h + j() * h], [x0 + j() * w, y0 + h + j() * h]])
    M = cv2.getPerspectiveTransform(src, dst)
    pg = cv2.warpPerspective(img, M, (W, H))
    m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))[..., None] / 255.0
    return (pg * m + bg * (1 - m)).astype(np.uint8), move_boxes(boxes, M, W, H)


def lighting(img, rng):
    img = img.astype(np.float32) * rng.uniform(0.7, 1.15) + rng.uniform(-30, 25)
    if rng.rand() < 0.5:
        h, w = img.shape[:2]
        a = rng.uniform(0, 2 * np.pi)
        g = np.cos(a) * np.arange(w)[None, :] / w + np.sin(a) * np.arange(h)[:, None] / h
        g = (g - g.min()) / (np.ptp(g) + 1e-6)
        img *= (1 - rng.uniform(0.2, 0.5) * g)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def degrade(img, rng, blur_max=1.3, jpeg_min=35):
    if rng.rand() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, blur_max))
    q = int(rng.uniform(jpeg_min, 95))
    return cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def phone_like(img, boxes, other, rng, clean: bool = False, max_skew=8.0, bg_scale=(0.70, 0.92),
               jitter=0.05, blur_max=1.3, jpeg_min=35, clean_p=0.0, bg_f32=False):
    """Return (augmented image, moved boxes). `other` is another page for show-through;
    boxes may be None (orientation data), then [] comes back.

    clean=True gives a near-clean version (skew within +-2 degrees, JPEG only).
    clean_p is the chance of returning an untouched-but-compressed scan (ORIENT preset).
    """
    boxes = [list(map(float, b)) for b in (boxes or [])]
    if clean:
        img, boxes = skew(img, boxes, rng.uniform(-2, 2))
        return degrade(img, rng, blur_max, jpeg_min), boxes
    if clean_p and rng.rand() < clean_p:
        return degrade(img, rng, blur_max, jpeg_min), boxes
    if rng.rand() < 0.35:
        img = ink_tint(img, rng)
    if rng.rand() < 0.35:
        img = show_through(img, other, rng)
    img, boxes = skew(img, boxes, rng.uniform(-max_skew, max_skew))
    if rng.rand() < 0.6:
        img, boxes = on_background(img, boxes, rng, bg_scale, jitter, bg_f32)
    return degrade(lighting(img, rng), rng, blur_max, jpeg_min), boxes


def yolo_lines(boxes, W, H, cls: int = 0):
    """YOLO label lines for axis-aligned boxes."""
    return [f'{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}'
            for x1, y1, x2, y2 in boxes]
