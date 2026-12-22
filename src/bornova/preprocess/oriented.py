"""Tilted word boxes that follow the writing (segmentation v2, no extra training).

The page detector returns axis-aligned boxes. For each word this module looks at the ink inside
its box, finds the direction of the writing (principal axis of the ink pixels) and returns a
tilted rectangle around the word, plus a crop rotated level along that direction.

Which angle is used for a word:
* the ink angle when the word is clearly elongated (long words, steep single words);
* the angle of its line (from layout) when the word is short and roundish ("কি", "সে"),
  because the ink of a short word does not say which way the line runs;
* when both are available and agree within 10 degrees, the line angle (smoother on curved lines).

Limits: a word the detector missed gets no box; ink of a neighbouring line that touches the
word is counted with it.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .layout import layout


def _ink(gray):
    vals = gray.reshape(-1, 1)
    if gray.size < 20 or np.ptp(gray) < 30:
        return None
    t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (gray <= t).astype(np.uint8)


def word_ink_points(page, box, pad: int = 2, quad=None):
    """(x, y) page coordinates of the word's own ink inside its box: ink connected (after a small
    dilation) to the middle of the box; ink of neighbours reaching into the corners is left out.
    With `quad` (a tilted quadrilateral from steep.py) only ink inside it, grown by a few pixels, counts."""
    H, W = page.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(x1 - pad, 0), max(y1 - pad, 0), min(x2 + pad, W), min(y2 + pad, H)
    g = page[y1:y2, x1:x2]
    g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g
    ink = _ink(g)
    if ink is None or not ink.any():
        return None
    if quad is not None:
        m = np.zeros_like(ink)
        cv2.fillPoly(m, [np.round(np.asarray(quad) - [x1, y1]).astype(np.int32)], 1)
        m = cv2.dilate(m, np.ones((7, 7), np.uint8))
        ink = ink & m
        if not ink.any():
            return None
    h, w = ink.shape
    k = max(3, int(round(min(h, w) * 0.15)) | 1)
    n, lab = cv2.connectedComponents(cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    core = lab[int(h * 0.25):max(int(h * 0.75), int(h * 0.25) + 1), int(w * 0.25):max(int(w * 0.75), int(w * 0.25) + 1)]
    keep = set(np.unique(core)) - {0}
    if not keep:                                     # nothing in the middle: take the biggest blob
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        keep = {int(sizes.argmax())}
    ys, xs = np.where(np.isin(lab, list(keep)) & (ink > 0))
    if len(xs) < 10:
        return None
    return np.stack([xs + x1, ys + y1], 1).astype(np.float64)


def ink_direction(pts):
    """Angle (deg, image coordinates: y down, so writing rising to the right is negative) of the
    ink's principal axis in (-90, 90], and how elongated the ink is (>= 1)."""
    c = pts.mean(0)
    cov = np.cov((pts - c).T)
    ev, evec = np.linalg.eigh(cov)
    vx, vy = evec[:, 1]
    a = math.degrees(math.atan2(vy, vx))
    if a <= -90: a += 180
    if a > 90: a -= 180
    elong = math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))
    return a, elong


def tilted_rect(pts, angle, pad: float = 3.0):
    """Tilted rectangle around the ink along `angle`: centre (x, y), size (w, h), 4 corners."""
    t = math.radians(angle)
    u = np.array([math.cos(t), math.sin(t)]); v = np.array([-math.sin(t), math.cos(t)])
    pu, pv = pts @ u, pts @ v
    lo_u, hi_u = np.percentile(pu, [0.3, 99.7]); lo_v, hi_v = np.percentile(pv, [0.3, 99.7])
    lo_u -= pad; hi_u += pad; lo_v -= pad; hi_v += pad
    cu, cv_ = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
    centre = cu * u + cv_ * v
    w, h = hi_u - lo_u, hi_v - lo_v
    corners = np.array([centre - w / 2 * u - h / 2 * v, centre + w / 2 * u - h / 2 * v,
                        centre + w / 2 * u + h / 2 * v, centre - w / 2 * u + h / 2 * v])
    return (float(centre[0]), float(centre[1])), (float(w), float(h)), corners


def rect_crop(page, centre, size, angle):
    """The tilted rectangle cut out and rotated level."""
    w, h = max(int(round(size[0])), 2), max(int(round(size[1])), 2)
    M = cv2.getRotationMatrix2D(centre, angle, 1.0)
    M[0, 2] += w / 2 - centre[0]; M[1, 2] += h / 2 - centre[1]
    border = tuple(float(v) for v in np.median(page.reshape(-1, page.shape[2] if page.ndim == 3 else 1)[::97], 0))
    return cv2.warpAffine(page, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def oriented_words(page, boxes, lines=None, elong_min: float = 1.8, agree_deg: float = 10.0, quads=None):
    """One dict per word in reading order:
    {line, word, box (axis-aligned), angle, source ('ink' | 'line' | 'steep'), quad (4x2 corners), image (level crop)}.
    `quads` (aligned with boxes, None for ordinary boxes) marks steep words found by steep.py: their
    angle comes from their own ink inside the quadrilateral."""
    B = np.asarray(boxes, float).reshape(-1, 4)
    quads = [None] * len(B) if quads is None else quads
    lines = layout(B) if lines is None else lines
    out = []
    for li, o in enumerate(lines):
        multi = len(o['idx']) >= 2
        for wi, (k, a_line) in enumerate(zip(o['idx'], o['angles'])):
            pts = word_ink_points(page, B[k], quad=quads[k])
            if pts is None:                           # no usable ink: keep the detector box
                x1, y1, x2, y2 = B[k]
                quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
                ang, src = float(a_line), 'line'
                centre, size = ((x1 + x2) / 2, (y1 + y2) / 2), (x2 - x1, y2 - y1)
            else:
                a_ink, elong = ink_direction(pts)
                if quads[k] is not None:
                    ang, src = a_ink, 'steep'
                elif elong >= elong_min and not (multi and abs(a_ink - a_line) < agree_deg):
                    ang, src = a_ink, 'ink'
                else:
                    ang, src = float(a_line), 'line'
                centre, size, quad = tilted_rect(pts, ang)
            out.append({'line': li, 'word': wi, 'box': B[k].tolist(), 'angle': float(ang), 'source': src,
                        'quad': quad, 'image': rect_crop(page, centre, size, ang)})
    return out
