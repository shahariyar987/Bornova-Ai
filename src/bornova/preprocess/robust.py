"""Synthetic corruptions for robustness tests, and rotation helpers with exact box transforms."""
from __future__ import annotations

import cv2
import numpy as np

from .page import to_gray

CONDITIONS = ["clean", "rot5", "rot10", "noise", "blur", "jpeg", "shadow", "contrast", "warp"]


def bgcol(im):
    """Median paper colour (tuple for colour images, int for grey)."""
    if im.ndim == 3:
        return tuple(int(v) for v in np.median(im.reshape(-1, im.shape[2]), axis=0))
    return int(np.median(im))


def rot(im, deg):
    """Rotate on an enlarged canvas filled with paper colour; returns image and 2x3 matrix."""
    H, W = im.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(H * s + W * c), int(H * c + W * s)
    M[0, 2] += nW / 2 - W / 2
    M[1, 2] += nH / 2 - H / 2
    return cv2.warpAffine(im, M, (nW, nH), borderValue=bgcol(im)), M


def rot_boxes(boxes, M, W, H):
    """Axis-aligned boxes after an affine transform (bounding box of the 4 corners)."""
    out = []
    for x1, y1, x2, y2 in boxes:
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], float) @ np.asarray(M).T
        out.append((max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min())),
                    min(W - 1, int(pts[:, 0].max())), min(H - 1, int(pts[:, 1].max()))))
    return out


def compose(M2, M1):
    """Matrix of 'apply M1, then M2'."""
    return (np.vstack([M2, [0, 0, 1]]) @ np.vstack([M1, [0, 0, 1]]))[:2]


def deskew(im, max_deg=12, step=0.5):
    """Angle (degrees) that, passed to rot(), makes text lines horizontal."""
    g = cv2.resize(to_gray(im), None, fx=0.25, fy=0.25)
    ink = (255 - g).astype(np.uint8)
    angles = sorted(np.arange(-max_deg, max_deg + 1e-6, step), key=abs)  # ties (e.g. blank page) -> 0 deg
    return float(max(angles, key=lambda d: np.var(rot(ink, d)[0].sum(1))))


def warp(im, gold, rng, text_h=None):
    """Smooth elastic distortion (wavy lines, folded paper); gold boxes move with the same field.

    Amplitude = 0.15 x text height (median gold box height), so pages and line crops get the same
    relative distortion. The field is made on a 1/8 grid and upsampled (fast on full pages).
    """
    H, W = im.shape[:2]
    if text_h is None:
        text_h = float(np.median([b[3] - b[1] for b in gold])) if gold else 0.05 * min(H, W)
    a, s = 0.15 * text_h, 3 * text_h
    h, w = max(8, H // 8), max(8, W // 8)

    def field():
        d = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), max(0.5, s / 8))
        d = cv2.resize(d, (W, H), interpolation=cv2.INTER_CUBIC)
        return (d * (a / (np.abs(d).max() + 1e-6))).astype(np.float32)

    dx, dy = field(), field()
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = cv2.remap(im, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    moved = []  # remap: new(x,y) = old(x+dx, y+dy), so an old point p lands near p - d(p)
    for x1, y1, x2, y2 in gold:
        xs = np.linspace(x1, x2, 6).astype(int).clip(0, W - 1)
        ys = np.linspace(y1, y2, 4).astype(int).clip(0, H - 1)
        X, Y = np.meshgrid(xs, ys)
        nx, ny = X - dx[Y, X], Y - dy[Y, X]
        moved.append((max(0, int(nx.min())), max(0, int(ny.min())), min(W - 1, int(nx.max())), min(H - 1, int(ny.max()))))
    return out, moved


def corrupt(name, im, gold, rng, fix_skew=False):
    """Apply one corruption. Rotations transform the ORIGINAL boxes once (no double inflation)."""
    if name == "clean":
        return im, gold
    if name.startswith("rot"):
        deg = float(name[3:]) * (1 if rng.random() < 0.5 else -1)
        out, M = rot(im, deg)
        if fix_skew:
            out, M2 = rot(out, deskew(out))
            M = compose(M2, M)
        return out, rot_boxes(gold, M, out.shape[1], out.shape[0])
    if name == "jpeg":
        _, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 15])
        return cv2.imdecode(b, 1), gold
    if name == "warp":
        return warp(im, gold, rng)
    f = im.astype(np.float32)
    W = im.shape[1]
    if name == "noise":
        f += rng.normal(0, 25, f.shape)
    elif name == "blur":
        f = cv2.GaussianBlur(f, (0, 0), 1.5)
    elif name == "shadow":
        g = np.linspace(1.0, 0.45, W, dtype=np.float32)[None, :, None]
        f *= g if rng.random() < 0.5 else g[:, ::-1]
    elif name == "contrast":
        f = 160 + 0.4 * (f - 160)
    else:
        raise ValueError(name)
    return np.clip(f, 0, 255).astype(np.uint8), gold
