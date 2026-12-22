"""Steep words (about 25-105 degrees) that the page detector misses or cuts in half.

The detector was trained on words tilted up to about 15 degrees. Here the page is rotated by a
few angles (default -60, -30, 30, 60, 90); in each rotated copy the steep words look nearly level,
so the detector finds them whole. A detection is kept only when its ink really runs level in the
rotated copy (so ordinary words seen at a slant are ignored) and the word is steep on the page.
Its box is mapped back to the page as a tilted quadrilateral. Detector boxes on the page that lie
mostly inside such a quadrilateral (a half word, a fragment) are replaced by it.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .oriented import ink_direction, word_ink_points
from .page_words import detect_words


def rotate_bound(img, deg):
    """Rotate by deg (counter-clockwise, cv2 convention) on a canvas large enough for the whole
    page. Returns the rotated image and the 2x3 matrix page -> rotated."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += W / 2 - w / 2; M[1, 2] += H / 2 - h / 2
    border = tuple(float(v) for v in np.median(img.reshape(-1, img.shape[2] if img.ndim == 3 else 1)[::97], 0))
    return cv2.warpAffine(img, M, (W, H), borderValue=border), M


def _quad_angle(q):
    """Direction (deg, image coordinates) of the quadrilateral's first edge, in (-90, 90]."""
    a = math.degrees(math.atan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0]))
    while a <= -90: a += 180
    while a > 90: a -= 180
    return a


def _overlap(a, b, shape):
    """Area of polygon a inside polygon b, divided by the area of a (rasterised at 1/4 scale)."""
    s = 0.25
    H, W = max(int(shape[0] * s), 1), max(int(shape[1] * s), 1)
    ma = np.zeros((H, W), np.uint8); mb = np.zeros((H, W), np.uint8)
    cv2.fillPoly(ma, [np.round(a * s).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(b * s).astype(np.int32)], 1)
    na = int(ma.sum())
    return 0.0 if na == 0 else float((ma & mb).sum()) / na


def _box_quad(b):
    x1, y1, x2, y2 = b
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)


def steep_words(det, page, angles=(-60, -30, 30, 60, 90), min_tilt: float = 22.0, level_tol: float = 15.0,
                elong_min: float = 1.5, max_len: float = 3.5, page_boxes=None, **detect_kw):
    """Tilted quadrilaterals (4x2, page coordinates) of steep words found in rotated copies.
    `page_boxes` (the ordinary detections) set the usual word size: a candidate longer than
    `max_len` x the median word length, or thicker than 2.5 x the median word height, is not a
    word (a spiral binding seen sideways, a ruled line)."""
    L_ref = H_ref = None
    if page_boxes is not None and len(page_boxes):
        PB = np.asarray(page_boxes, float).reshape(-1, 4)
        L_ref = float(np.median(np.maximum(PB[:, 2] - PB[:, 0], PB[:, 3] - PB[:, 1])))
        H_ref = float(np.median(np.minimum(PB[:, 2] - PB[:, 0], PB[:, 3] - PB[:, 1])))
    found = []
    for a in angles:
        R, M = rotate_bound(page, a)
        Minv = cv2.invertAffineTransform(M)
        P, _ = detect_words(det, R, **detect_kw)
        for box in np.asarray(P, float).reshape(-1, 4):
            pts = word_ink_points(R, box)
            if pts is None:
                continue
            ang, el = ink_direction(pts)
            if el < elong_min or abs(ang) > level_tol:   # not a level word in this copy
                continue
            if L_ref is not None:
                bw, bh = box[2] - box[0], box[3] - box[1]
                if bw > max_len * L_ref or bh > 2.5 * H_ref:
                    continue
            q = cv2.transform(_box_quad(box)[None], Minv)[0]
            tilt = _quad_angle(q)
            if abs(tilt) < min_tilt and abs(a) != 90:    # ordinary word: the page pass handles it
                continue
            found.append({'quad': q, 'level': abs(ang), 'area': float((box[2] - box[0]) * (box[3] - box[1]))})
    # the same word seen in two rotated copies: keep the larger detection (a copy where the word is
    # still a bit tilted may return only part of it), then the one where it lies most level
    found.sort(key=lambda f: (-f['area'], f['level']))
    kept = []
    for f in found:
        if all(_overlap(f['quad'], k['quad'], page.shape) < 0.4 and _overlap(k['quad'], f['quad'], page.shape) < 0.4
               for k in kept):
            kept.append(f)
    return [k['quad'] for k in kept]


def _ink_inside(page, box, quad):
    """Share of the box's own ink that lies inside the quadrilateral (grown by a few pixels)."""
    pts = word_ink_points(page, box)
    if pts is None:
        return 0.0, None
    x0, y0 = np.floor(np.minimum(pts.min(0), quad.min(0))).astype(int) - 5
    x1, y1 = np.ceil(np.maximum(pts.max(0), quad.max(0))).astype(int) + 5
    m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(m, [np.round(quad - [x0, y0]).astype(np.int32)], 1)
    m = cv2.dilate(m, np.ones((7, 7), np.uint8))
    p = np.round(pts - [x0, y0]).astype(int)
    return float(m[p[:, 1], p[:, 0]].mean()), pts


def _pts_in_box(pts, b, grow=0.0):
    x1, y1, x2, y2 = b
    return float(((pts[:, 0] >= x1 - grow) & (pts[:, 0] <= x2 + grow) &
                  (pts[:, 1] >= y1 - grow) & (pts[:, 1] <= y2 + grow)).mean())


def merge_steep(page, boxes, quads, inside: float = 0.6, level_deg: float = 12.0):
    """Page boxes plus steep-word quadrilaterals. Returns (axis boxes, quads) aligned; quads[i] is
    None for an ordinary detector box.

    * A steep quad is dropped when its own ink lies (>= 70%) inside a level page word: it is a piece
      of a word the page pass already has (e.g. the last letter of "কারণ" seen at a slant).
    * A steep quad is dropped when a page box already holds that ink as a level word (most of the
      box's ink inside the quad and that ink runs level): the page pass saw the word whole.
    * Otherwise page boxes whose ink lies mostly (>= `inside`) in the quad (a half word, a fragment)
      are dropped and the quad stays."""
    B = [list(map(float, b)) for b in np.asarray(boxes, float).reshape(-1, 4)]
    level = []
    for b in B:
        pts = word_ink_points(page, b)
        ok = pts is not None and len(pts) > 10
        if ok:
            a, el = ink_direction(pts)
            ok = abs(a) <= level_deg and el >= 2.0
        level.append(ok)
    drop, keep_q = set(), []
    for q in quads:
        x1, y1 = q.min(0); x2, y2 = q.max(0)
        qpts = word_ink_points(page, [x1, y1, x2, y2], quad=q)
        if qpts is None or len(qpts) < 20:
            continue                                   # no ink of its own
        if any(level[i] and _pts_in_box(qpts, b, grow=4) >= 0.7 for i, b in enumerate(B)):
            continue                                   # a piece of a word the page pass already has
        hits, level_word = [], False
        for i, b in enumerate(B):
            frac, pts = _ink_inside(page, b, q)
            if frac >= inside:
                hits.append(i)
                ang, el = ink_direction(pts)
                if abs(ang) <= level_deg and el >= 2.0:
                    level_word = True
        if level_word:
            continue
        drop.update(hits); keep_q.append(q)
    out_b = [b for i, b in enumerate(B) if i not in drop]
    out_q = [None] * len(out_b)
    H, W = page.shape[:2]
    for q in keep_q:
        x1, y1 = np.clip(q.min(0), 0, [W, H]); x2, y2 = np.clip(q.max(0), 0, [W, H])
        out_b.append([float(x1), float(y1), float(x2), float(y2)]); out_q.append(q)
    return out_b, out_q


def arrange_lines(boxes, quads):
    """Lines in reading order: ordinary words grouped by layout(); each steep word is a line of its
    own, placed by the height of its centre (its tall box would otherwise join straight lines)."""
    from .layout import layout
    B = np.asarray(boxes, float).reshape(-1, 4)
    ordinary = [i for i, q in enumerate(quads) if q is None]
    lines = []
    if ordinary:
        for o in layout(B[ordinary]):
            idx = [ordinary[k] for k in o['idx']]
            lines.append({'idx': idx, 'angles': list(o['angles']),
                          'y': float(np.median((B[idx, 1] + B[idx, 3]) / 2))})
    for i, q in enumerate(quads):
        if q is not None:
            lines.append({'idx': [i], 'angles': [0.0], 'y': float(np.asarray(q)[:, 1].mean())})
    lines.sort(key=lambda o: o['y'])
    return lines
